"""Async OpenAI-compatible client with retries, timeouts, streaming.
 
The only network-facing module. Uses openai.AsyncOpenAI under the hood.
Retry policy: exponential backoff on transient failures (timeout, connection,
5xx, rate-limit); immediate fail on auth/400/etc.
"""
 
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import httpx
from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI, RateLimitError
from tenacity import (
    AsyncRetrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from squishy.degenerate import RepetitionWatch
from squishy.errors import LLMError

log = logging.getLogger("squishy.client")
 
TRANSIENT_ERRORS: tuple[type[Exception], ...] = (
    APITimeoutError,
    APIConnectionError,
    RateLimitError,
    httpx.TimeoutException,
    httpx.ConnectError,
    # A local LLM server (vLLM/LM Studio/llama.cpp) dropping the connection
    # mid-generation raises these — NOT ConnectError — while the SSE body is
    # being iterated. Without them here the disconnect is neither retried nor
    # translated to LLMError, and a raw httpx error escapes the client seam.
    httpx.RemoteProtocolError,
    httpx.ReadError,
    httpx.WriteError,
    httpx.PoolTimeout,
)


def _is_transient(exc: BaseException) -> bool:
    """Return True for transient errors that should be retried.

    Includes connection/timeout errors plus 5xx APIStatusError (server errors
    from vLLM restarts, OOM recovery, etc.).
    """
    if isinstance(exc, TRANSIENT_ERRORS):
        return True
    if isinstance(exc, APIStatusError) and exc.status_code >= 500:
        return True
    return False
 
 
@dataclass
class ToolCall:
    id: str
    name: str
    args: dict[str, Any]
 
 
@dataclass
class CompletionResult:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = ""
    usage: dict[str, int] | None = field(default_factory=dict)
    reasoning: str = ""  # Qwen3 thinking / chain-of-thought (separate from text)

    @property
    def prompt_tokens(self) -> int:
        return (self.usage or {}).get("prompt_tokens", 0)

    @property
    def completion_tokens(self) -> int:
        return (self.usage or {}).get("completion_tokens", 0)

    @property
    def total_tokens(self) -> int:
        return (self.usage or {}).get("total_tokens", 0)
 
 
OnTextFn = Callable[[str], Awaitable[None] | None]
# Fired when tenacity is about to sleep before retrying a transient error.
# Receives (attempt_number, max_attempts, exception) so the caller can
# both warn the user and reset any in-flight streaming state — without
# the reset, a partial first-attempt stream gets concatenated with the
# retry's full response and the user sees garbled output.
OnRetryFn = Callable[[int, int, BaseException], None]
 
 
# Fields squishy sets itself on every request. A raw extra_body that forced
# one would win silently -- a forced temperature, for one, would switch off
# the loop-escape boost -- so it is refused with the flag to use instead.
RESERVED_BODY_KEYS = {
    "model": "--model",
    "messages": None,
    "tools": "--tools",
    "tool_choice": None,
    "temperature": "--temperature",
    "max_tokens": "--max-tokens",
    "max_completion_tokens": "--max-tokens",
    "stream": None,
    "stream_options": None,
}


def validate_sampling(
    top_p: float | None,
    top_k: int | None,
    min_p: float | None,
    extra_body: dict[str, Any],
) -> None:
    """Raise ValueError on a sampling setting no server would accept."""
    if top_p is not None and not 0.0 < top_p <= 1.0:
        raise ValueError(f"top_p must be in (0, 1], got {top_p}")
    if top_k is not None and top_k < 0:
        raise ValueError(f"top_k must be 0 or more, got {top_k}")
    if min_p is not None and not 0.0 <= min_p <= 1.0:
        raise ValueError(f"min_p must be in [0, 1], got {min_p}")
    if not isinstance(extra_body, dict):
        raise ValueError("extra_body must be a JSON object")
    for key in extra_body:
        if key in RESERVED_BODY_KEYS:
            flag = RESERVED_BODY_KEYS[key]
            fix = f"; use {flag}" if flag else ""
            raise ValueError(f"extra_body may not set {key!r}: squishy sets it itself{fix}")


@dataclass
class Client:
    base_url: str
    api_key: str
    model: str
    temperature: float = 0.3
    max_tokens: int = 8192
    request_timeout: float = 120.0
    max_retries: int = 8
    context_window: int = 0  # discovered from endpoint; 0 = unknown (no % display)
    thinking: bool = False
    # Sampling beyond temperature. `None` sends nothing and leaves the server's
    # default; top_k and min_p are not OpenAI fields, so they travel in
    # extra_body, which llama.cpp, vLLM and Ollama all read.
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    extra_body: dict[str, Any] = field(default_factory=dict)
    """Our own retry count. The underlying SDK retries are disabled to avoid double-counting."""

    # Number of retries consumed by the most recent `complete()` call.
    # Reset at the top of each call, incremented in tenacity's before_sleep
    # callback.  The agent loop reads this to detect retry storms (vLLM
    # transient outages eating the per-task budget).
    last_call_retries: int = 0

    _client: AsyncOpenAI = field(init=False, repr=False)
 
    def __post_init__(self) -> None:
        validate_sampling(self.top_p, self.top_k, self.min_p, self.extra_body)
        self._client = AsyncOpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=self.request_timeout,
            max_retries=0,
        )
 
    async def aclose(self) -> None:
        await self._client.close()
 
    async def __aenter__(self) -> Client:
        return self
 
    async def __aexit__(self, *_: Any) -> None:
        await self.aclose()

    async def health(self) -> bool:
        try:
            await self._client.models.list()
            return True
        except Exception as e:  # noqa: BLE001
            log.debug("health check failed: %s", e)
            return False

    async def wait_until_loaded(
        self, *, timeout: float = 600.0, interval: float = 2.0,
        on_wait: Callable[[], None] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        """Block while a llama.cpp server says it is still loading its model.

        It answers 503 "Loading model" for minutes on a cold disk; treating
        that as an unreachable endpoint gave the wrong model name and window.
        """
        url = self.base_url.rstrip("/").removesuffix("/v1") + "/health"
        deadline = time.monotonic() + timeout
        waiting = False
        async with httpx.AsyncClient(timeout=5.0, transport=transport) as http:
            while time.monotonic() < deadline:
                try:
                    reply = await http.get(url)
                except httpx.HTTPError:
                    return
                if reply.status_code != 503 or "loading" not in reply.text.lower():
                    return
                if not waiting and on_wait is not None:
                    on_wait()
                waiting = True
                await asyncio.sleep(interval)

    async def discover_context_window(
        self, *, timeout: float = 5.0, transport: httpx.AsyncBaseTransport | None = None,
    ) -> int:
        """Ask a llama.cpp server for its context size (``GET /props``).

        llama.cpp does not put ``context_length`` on ``/v1/models``, so without
        this squishy assumed 32k against a server started with ``-c 8192`` and
        sized history and tool output for a window four times too large. The
        server answers the first request past its window with an error, which
        on a small model is most of a run. Returns 0, quietly, when the
        endpoint has no such route.
        """
        root = self.base_url.rstrip("/")
        if root.endswith("/v1"):
            root = root[:-3]
        try:
            async with httpx.AsyncClient(timeout=timeout, transport=transport) as http:
                r = await http.get(f"{root}/props")
            if r.status_code != 200:
                return 0
            settings = r.json().get("default_generation_settings") or {}
            n = settings.get("n_ctx")
            if isinstance(n, int) and n > 0:
                self.context_window = n
                return n
        except Exception as e:  # noqa: BLE001
            log.debug("context window discovery failed: %s", e)
        return 0

    async def discover_model_name(self, *, timeout: float = 10.0) -> str:
        """Try to discover the actual model name from the endpoint.

        Bounded by a tight per-call timeout (default 10s) so a down
        endpoint can't strand the user on a 120s blank-screen wait
        before the REPL prompt appears. The configured model name is
        used as the fallback, and the failure is logged at WARNING
        so callers can surface it.

        As a side-effect, sets ``self.context_window`` when the endpoint
        exposes it (LM Studio returns ``context_length`` on model objects).
        """
        try:
            # Try to list models and get the first one
            models = await asyncio.wait_for(
                self._client.models.list(), timeout=timeout,
            )
            if models.data:
                model = models.data[0]
                # LM Studio (and some vLLM builds) expose context_length.
                ctx = getattr(model, "context_length", None)
                if isinstance(ctx, int) and ctx > 0:
                    self.context_window = ctx
                return model.id
        except TimeoutError:
            log.warning(
                "model discovery timed out after %.1fs against %s — "
                "endpoint may be down; using configured model name",
                timeout, self.base_url,
            )
        except Exception as e:  # noqa: BLE001
            log.warning(
                "model discovery failed against %s: %s — using configured model name",
                self.base_url, e,
            )

        # Return configured model name if discovery fails
        return self.model

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        stream: bool = True,
        on_text: OnTextFn | None = None,
        on_retry: OnRetryFn | None = None,
        temperature: float | None = None,
    ) -> CompletionResult:
        """Run one chat completion. Retries transient failures with exponential backoff.

        ``on_retry`` (optional) is invoked just before each backoff sleep
        with ``(attempt_number, max_attempts, exception)``. The agent
        wires this to ``display.reset_streaming`` + a warn line so (a)
        the partial first-attempt stream is dropped before the retry
        appends to it, and (b) the user knows the wait isn't a hang.
        """
        # Reset per-call retry counter so the agent can read how many retries
        # this single completion consumed.
        self.last_call_retries = 0

        def _bump_retries(retry_state: Any) -> None:
            self.last_call_retries += 1
            if on_retry is not None:
                exc = None
                outcome = getattr(retry_state, "outcome", None)
                if outcome is not None:
                    try:
                        exc = outcome.exception()
                    except Exception:  # noqa: BLE001
                        exc = None
                try:
                    on_retry(
                        retry_state.attempt_number,
                        self.max_retries,
                        exc or RuntimeError("transient error"),
                    )
                except Exception:  # noqa: BLE001
                    # Never let a flaky display callback break the retry loop.
                    log.debug("on_retry callback failed", exc_info=True)

        try:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(self.max_retries),
                wait=wait_exponential(multiplier=2, min=2, max=60),
                retry=retry_if_exception(_is_transient),
                before_sleep=_bump_retries,
                reraise=True,
            ):
                with attempt:
                    if attempt.retry_state.attempt_number > 1:
                        log.warning(
                            "retry %d/%d after transient error",
                            attempt.retry_state.attempt_number,
                            self.max_retries,
                        )
                    if stream:
                        return await self._complete_stream(
                            messages, tools, on_text, temperature,
                        )
                    return await self._complete_sync(messages, tools, temperature)
        except APIStatusError as e:
            # Azure / OpenAI content-filter rejections are 400s with
            # `content_filter` in the body.  These are deterministic — retrying
            # the same prompt will never succeed.  Surface them with a stable
            # marker so the agent loop can fail-fast on this instance instead
            # of burning the whole retry budget.
            msg = str(getattr(e, "message", "")) or str(e)
            msg_lower = msg.lower()
            if e.status_code == 400 and "content_filter" in msg_lower:
                raise LLMError(f"content_filter: {msg}") from e
            # Azure-strict schema violation: orphan tool_calls (assistant
            # message has tool_calls without paired tool responses), OR the
            # reverse — a role="tool" message not preceded by a matching
            # assistant tool_calls.  Same request will fail forever —
            # fail-fast instead of retrying.
            if e.status_code == 400 and (
                "tool_call_ids did not have response" in msg_lower
                or "must be followed by tool messages" in msg_lower
                or "must be a response to a preceding message" in msg_lower
                or ("role" in msg_lower and "tool" in msg_lower and "preceding" in msg_lower)
            ):
                raise LLMError(f"azure_strict_orphan_tool_calls: {msg}") from e
            raise LLMError(f"LLM returned {e.status_code}: {e.message}") from e
        except TRANSIENT_ERRORS as e:  # retries exhausted (reraise=True path)
            raise LLMError(f"transient error after {self.max_retries} retries: {e}") from e
        except LLMError:
            raise
        except Exception as e:  # noqa: BLE001
            # Catch-all so nothing untyped escapes the client seam — the
            # facade promises only squishy.errors types cross this boundary.
            # asyncio.CancelledError / KeyboardInterrupt are BaseException,
            # not Exception, so they still propagate for clean cancellation.
            raise LLMError(f"unexpected client error: {type(e).__name__}: {e}") from e
 
    def _build_create_kwargs(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
        temperature: float | None = None,
    ) -> dict[str, Any]:
        # gpt-5 / o-series reasoning models reject `max_tokens` and require
        # `max_completion_tokens` instead.  Detect by model name prefix.
        m = (self.model or "").lower()
        is_reasoning_family = (
            m.startswith("gpt-5") or m.startswith("o1") or m.startswith("o3")
            or m.startswith("o4")
        )
        kwargs: dict[str, Any] = dict(
            model=self.model,
            messages=wire_messages(messages),
            tools=tools or None,
            tool_choice="auto" if tools else None,
            temperature=self.temperature if temperature is None else temperature,
        )
        if is_reasoning_family:
            kwargs["max_completion_tokens"] = self.max_tokens
        else:
            kwargs["max_tokens"] = self.max_tokens
        if self.top_p is not None:
            kwargs["top_p"] = self.top_p
        extra = self._extra_body()
        if extra:
            kwargs["extra_body"] = extra
        return kwargs

    def _extra_body(self) -> dict[str, Any]:
        extra: dict[str, Any] = {}
        if self.top_k is not None:
            extra["top_k"] = self.top_k
        if self.min_p is not None:
            extra["min_p"] = self.min_p
        for key, value in self.extra_body.items():
            extra[key] = dict(value) if isinstance(value, dict) else value
        if self.thinking:
            # Enable Qwen3 thinking mode — the model uses the `reasoning` field
            # for chain-of-thought, which improves tool-call formatting.
            kwargs = dict(extra.get("chat_template_kwargs") or {})
            kwargs["enable_thinking"] = True
            extra["chat_template_kwargs"] = kwargs
        return extra

    async def _complete_sync(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
        temperature: float | None = None,
    ) -> CompletionResult:
        resp = await self._client.chat.completions.create(
            **self._build_create_kwargs(messages, tools, temperature),
            stream=False,
        )
        choice = resp.choices[0]
        msg = choice.message
        calls: list[ToolCall] = []
        for tc in getattr(msg, "tool_calls", None) or []:
            calls.append(_parse_tool_call(tc.id, tc.function.name, tc.function.arguments or "{}"))
        # Capture reasoning separately for training data export.
        reasoning = (
            getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None) or ""
        )
        # Fallback: some models (Qwen3 thinking mode) put text in `reasoning`.
        # Use `is None` check so an explicit empty-string content doesn't leak reasoning.
        text = msg.content if msg.content is not None else (reasoning or "")
        # Fallback: parse XML tool calls from text when server doesn't parse them.
        if not calls and text:
            xml_calls = _parse_xml_tool_calls(text)
            if xml_calls:
                calls = xml_calls
                text = _strip_xml_tool_calls(text)
                log.debug("parsed %d XML tool call(s) from text", len(calls))
        if not calls and text:
            calls, text = _json_calls_from_text(text, tools)
        text = strip_echoed_tool_responses(text)
        return CompletionResult(
            text=text,
            tool_calls=calls,
            finish_reason=choice.finish_reason or "",
            usage=_usage_dict(resp.usage),
            reasoning=reasoning,
        )
 
    async def _complete_stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        on_text: OnTextFn | None,
        temperature: float | None = None,
    ) -> CompletionResult:
        stream: AsyncIterator[Any] = await self._client.chat.completions.create(
            **self._build_create_kwargs(messages, tools, temperature),
            stream=True,
            stream_options={"include_usage": True},
        )
        # One watch per channel: a reply can degenerate in its visible text,
        # its reasoning, or inside a tool call's arguments (a write_file whose
        # content is one line repeated until the token cap).
        text_watch, reasoning_watch, args_watch = (
            RepetitionWatch(), RepetitionWatch(), RepetitionWatch(min_span=1200, min_copies=8)
        )
        degenerate = ""
 
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        tc_buf: dict[int, dict[str, str]] = {}
        finish_reason = ""
        usage: dict[str, int] = {}

        async for chunk in stream:
            if not chunk.choices:
                # Some providers send a final chunk with usage but no choices.
                chunk_usage = getattr(chunk, "usage", None)
                if chunk_usage is not None:
                    usage = _usage_dict(chunk_usage)
                continue
            delta = chunk.choices[0].delta
            # Capture reasoning separately for training data export.
            delta_reasoning = (
                getattr(delta, "reasoning", None)
                or getattr(delta, "reasoning_content", None)
            )
            if delta_reasoning:
                reasoning_parts.append(delta_reasoning)
                if reasoning_watch.feed(delta_reasoning):
                    degenerate = "reasoning"
            raw_content = getattr(delta, "content", None)
            if raw_content is not None:
                text_parts.append(raw_content)
                if text_watch.feed(raw_content):
                    degenerate = "text"
                if on_text is not None:
                    result = on_text(raw_content)
                    if result is not None:
                        await result
            for tc in getattr(delta, "tool_calls", None) or []:
                idx = tc.index
                slot = tc_buf.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                if tc.id:
                    slot["id"] = tc.id
                if tc.function and tc.function.name:
                    slot["name"] = tc.function.name
                if tc.function and tc.function.arguments:
                    slot["arguments"] += tc.function.arguments
                    if args_watch.feed(tc.function.arguments):
                        degenerate = "tool_args"
            if degenerate:
                # Stop paying for the rest of a reply that is repeating itself.
                # Closing the stream aborts the request server-side.
                with contextlib.suppress(Exception):
                    await stream.close()  # type: ignore[attr-defined]
                break
            if chunk.choices[0].finish_reason:
                finish_reason = chunk.choices[0].finish_reason
            # Capture usage from the final chunk if the provider includes it.
            chunk_usage = getattr(chunk, "usage", None)
            if chunk_usage is not None:
                usage = _usage_dict(chunk_usage)

        if degenerate:
            log.warning("stream degenerated into repetition (%s); cut off", degenerate)
            finish_reason = "repetition"
            if degenerate == "tool_args":
                tc_buf = {}  # truncated arguments are not a call worth running
        calls = [
            _parse_tool_call(
                tc_buf[i]["id"] or f"call_{i}",
                tc_buf[i]["name"],
                tc_buf[i]["arguments"] or "{}",
            )
            for i in sorted(tc_buf)
        ]
        text = text_watch.kept_text() if degenerate == "text" else "".join(text_parts)
        reasoning = (
            reasoning_watch.kept_text() if degenerate == "reasoning"
            else "".join(reasoning_parts)
        )
        # Fallback: use reasoning as text when no content was streamed
        # (mirrors sync path: msg.content is None -> use reasoning).
        if not text and reasoning:
            text = reasoning
        # Fallback: parse XML tool calls from streamed text when server doesn't.
        if not calls and text:
            xml_calls = _parse_xml_tool_calls(text)
            if xml_calls:
                calls = xml_calls
                text = _strip_xml_tool_calls(text)
                log.debug("parsed %d XML tool call(s) from stream", len(calls))
        if not calls and text:
            calls, text = _json_calls_from_text(text, tools)
        text = strip_echoed_tool_responses(text)
        return CompletionResult(
            text=text,
            tool_calls=calls,
            finish_reason=finish_reason,
            usage=usage,
            reasoning=reasoning,
        )
 
 
def wire_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The messages as the endpoint should see them: private keys removed.

    The loop stamps bookkeeping on message dicts (``_squishy_anchor``,
    ``_squishy_read_path``, the step ledger's entry list). They are squishy's,
    not the protocol's; a strict endpoint may reject unknown fields, and a
    chat template that iterates a message's keys would render them.
    """
    out = []
    for m in messages:
        if any(k.startswith("_squishy") for k in m):
            m = {k: v for k, v in m.items() if not k.startswith("_squishy")}
        out.append(m)
    return out


# Where local servers listen by default: LM Studio, llama.cpp, Ollama, vLLM.
LOCAL_ENDPOINTS = (
    "http://127.0.0.1:1234/v1",
    "http://127.0.0.1:8080/v1",
    "http://127.0.0.1:11434/v1",
    "http://127.0.0.1:8000/v1",
)


async def probe_endpoints(
    candidates: list[str] | tuple[str, ...] = LOCAL_ENDPOINTS,
    *,
    timeout: float = 1.5,
    transport: httpx.AsyncBaseTransport | None = None,
) -> str | None:
    """The first base URL whose ``/models`` answers, or None.

    Lets ``squishy`` start with no flags at all against whatever local server
    happens to be running, instead of failing on LM Studio's port when the
    user started llama.cpp.
    """
    async with httpx.AsyncClient(timeout=timeout, transport=transport) as http:
        for url in candidates:
            try:
                r = await http.get(url.rstrip("/") + "/models")
            except Exception:  # noqa: BLE001
                continue
            if r.status_code == 200:
                return url
    return None


# Regex for Qwen3-style XML tool calls:
#   <tool_call>
#   <function=NAME>
#   <parameter=KEY>VALUE</parameter>
#   ...
#   </function>
#   </tool_call>
_XML_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*<function=(\w+)>(.*?)</function>\s*</tool_call>",
    re.DOTALL,
)
_XML_PARAM_RE = re.compile(
    r"<parameter=(\w+)>(.*?)</parameter>",
    re.DOTALL,
)


def _parse_xml_tool_calls(text: str) -> list[ToolCall]:
    """Extract tool calls from XML-formatted text (Qwen3-Coder fallback).

    Returns an empty list if no XML tool calls are found.
    """
    calls: list[ToolCall] = []
    for i, m in enumerate(_XML_TOOL_CALL_RE.finditer(text)):
        name = m.group(1)
        body = m.group(2)
        args: dict[str, Any] = {}
        for pm in _XML_PARAM_RE.finditer(body):
            key = pm.group(1)
            raw = pm.group(2).strip()
            # Try to parse as JSON for structured values (lists, dicts, numbers).
            try:
                args[key] = json.loads(raw)
            except (json.JSONDecodeError, ValueError):
                args[key] = raw
        calls.append(ToolCall(id=f"call_{i}", name=name, args=args))
    return calls


def _strip_xml_tool_calls(text: str) -> str:
    """Remove XML tool call blocks from text, returning remaining content."""
    return _XML_TOOL_CALL_RE.sub("", text).strip()


_HERMES_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_FENCE_RE = re.compile(r"```(?:json|tool_call)?\s*|```")


def _tool_names(tools: list[dict[str, Any]]) -> frozenset[str]:
    return frozenset(
        str((t.get("function") or {}).get("name", "")) for t in tools or [] if isinstance(t, dict)
    )


def _scan_json_calls(
    text: str, known: frozenset[str],
) -> list[tuple[int, int, ToolCall]]:
    """``(start, end, call)`` for every JSON object in ``text`` naming a known tool."""
    found: list[tuple[int, int, ToolCall]] = []
    decoder = json.JSONDecoder()
    i = text.find("{")
    while i != -1:
        try:
            obj, end = decoder.raw_decode(text, i)
        except ValueError:
            i = text.find("{", i + 1)
            continue
        if isinstance(obj, dict) and obj.get("name") in known:
            args = obj.get("arguments", obj.get("parameters", {}))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {"_tool_arg_error": "invalid JSON in tool arguments", "_raw": args[:800]}
            if not isinstance(args, dict):
                args = {"_tool_arg_error": "expected JSON object", "_raw": str(args)[:800]}
            found.append((i, end, ToolCall(
                id=f"call_json_{len(found)}", name=str(obj["name"]), args=args,
            )))
        i = text.find("{", end if isinstance(obj, dict) else i + 1)
    return found


def _parse_json_tool_calls(text: str, known: frozenset[str]) -> list[ToolCall]:
    """Tool calls a model wrote as JSON text instead of a structured call.

    Small models served without a matching tool-call parser (Qwen2.5-Coder
    0.5B under llama.cpp is the measured case) answer a task with
    ``{"name": "read_file", "arguments": {...}}`` as plain content, and the
    loop took that for a finished prose answer after one turn. Only names in
    the offered schema count, so a JSON example in prose is never executed.
    """
    return [c for _, _, c in _scan_json_calls(text, known)]


def _strip_json_tool_calls(text: str, known: frozenset[str]) -> str:
    spans = _scan_json_calls(text, known)
    out, last = [], 0
    for start, end, _ in spans:
        out.append(text[last:start])
        last = end
    out.append(text[last:])
    rest = "".join(out).replace("<tool_call>", "").replace("</tool_call>", "")
    return _FENCE_RE.sub("", rest).strip()


_ECHO_RE = re.compile(r"<tool_response>.*?(?:</tool_response>|$)", re.DOTALL)


def strip_echoed_tool_responses(text: str) -> str:
    """Drop ``<tool_response>`` blocks a model wrote into its own reply.

    The chat template wraps tool results in ``<tool_response>`` tags, and a
    small model imitates what it sees: Qwen2.5-Coder 1.5B answered a failing
    test run with ``<tool_response>\n\n</tool_response>``. Taken at face
    value that is a final prose answer and the run ends; stripped, it is
    the empty reply it really is, and the empty-response retry handles it.
    """
    if "<tool_response>" not in text:
        return text
    return _FENCE_RE.sub("", _ECHO_RE.sub("", text)).strip()


def _json_calls_from_text(
    text: str, tools: list[dict[str, Any]],
) -> tuple[list[ToolCall], str]:
    known = _tool_names(tools)
    if not known or "{" not in text:
        return [], text
    calls = _parse_json_tool_calls(text, known)
    if not calls:
        return [], text
    log.debug("parsed %d JSON tool call(s) from text", len(calls))
    return calls, _strip_json_tool_calls(text, known)


def _parse_tool_call(call_id: str, name: str, arguments: str) -> ToolCall:
    try:
        args = json.loads(arguments)
        if not isinstance(args, dict):
            args = {
                "_tool_arg_error": f"expected JSON object, got {type(args).__name__}",
                "_raw": arguments[:800],
            }
    except json.JSONDecodeError as e:
        # Surface a clear, actionable error so the tool dispatcher returns a
        # message the model can correct, instead of a silent "_raw" payload
        # that looks like a missing-required-field error downstream.
        args = {
            "_tool_arg_error": f"invalid JSON in tool arguments: {e}",
            "_raw": arguments[:800],
        }
    return ToolCall(id=call_id, name=name, args=args)
 
 
def _usage_dict(usage: Any) -> dict[str, int]:
    if usage is None:
        return {}
    return {
        "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
        "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
        "total_tokens": getattr(usage, "total_tokens", 0) or 0,
    }