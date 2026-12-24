# squishy

Minimal local-LLM coding agent. OpenAI-compatible.

A small async Python CLI + library that turns any OpenAI-compatible endpoint (LM Studio, vLLM, llama.cpp with `--api`) into a tool-calling coding assistant. 15 tools, one agent loop, no Docker stack, no Go proxy. Ships with SWE-bench and Terminal-bench harnesses.

![squishy finding and fixing a failing test](docs/images/cli-fix-a-test.png)

New here? **[Getting started](docs/getting-started.md)** covers installing,
model servers, the command line, the Python API and the git worker.

## Install

```bash
pip install git+https://github.com/pearsonkyle/squishy
```

Python 3.11+.

## Quick start

Start any OpenAI-compatible server, then run `squishy` in your repo:

```bash
llama-server -m model.gguf -c 16384 --jinja      # or LM Studio, Ollama, vLLM
squishy                                           # finds the server on its own
```

With no `--base-url`, squishy tries LM Studio's port first and then the usual
llama.cpp, Ollama and vLLM ports, picks the served model, and reads the real
context window from llama.cpp's `/props`. Be explicit when you need to:

```bash
squishy --base-url http://localhost:8080/v1 --model my-model
export SQUISHY_BASE_URL=http://localhost:8080/v1   # or via env / .env
```

Usage modes:

```bash
squishy                          # interactive REPL
squishy -m "create hello.py"     # one-shot (exit after)
echo "read pyproject.toml" | squishy   # pipe mode
```

In the REPL the bottom bar shows how full the context window is right now
(`ctx ▰▰▱▱▱▱▱▱ 4.1K/16.4K 25%`). `/context` breaks that down (system prompt,
task, step ledger, tool output) and `/compact` folds old steps immediately.
`@path` attaches a file, `!cmd` runs a shell command yourself, Shift+Tab
cycles the permission mode.

Useful flags:

```
--small                    preset for small models: minimal tools, 2048-token replies
--tools PROFILE            standard | minimal | graph | shell
--context fold|trim        history strategy (default fold, see below)
--max-tokens N             reply token cap per turn
--temperature T            sampling temperature (default 0.3)
--top-p P / --top-k K / --min-p P   sampling cutoffs; unset leaves the server default
--extra-body JSON          extra request fields, e.g. '{"chat_template_kwargs": {"enable_thinking": false}}'
--context-window N         override the detected window
--timeout SECONDS          overall per-turn wall-clock timeout
--request-timeout SECONDS  per-HTTP-request timeout (default 120)
--sandbox                  wrap run_command in Docker
--init                     build .squishy/index.json + graph.json before the REPL
```

Use the sampling the model card recommends. For Gemma 4:

```bash
squishy --temperature 1.0 --top-p 0.95 --top-k 64 \
  --extra-body '{"chat_template_kwargs": {"enable_thinking": false}}'
```

## Small models: context and loops

squishy is tuned for 1-8B models on a laptop or a CPU, where two things go
wrong: the context window fills up, and the model starts repeating itself.

**History is folded, not dropped.** Once the transcript passes 60% of the
window, the oldest steps are folded into a short ledger the model reads as
its own notes, one line per tool call with its outcome, down to 35%:

```
My earlier steps, folded to keep the context small ...
1. read_file(calc.py) → read lines 1-80
2. run_command(pytest -q) → exit 1: 2 failed, 3 passed
3. edit_file(calc.py) → error: old_str not found in calc.py
4. run_command(pytest -q) → exit 1: 2 failed, 3 passed (×2)
Repeated already: run_command(pytest -q) ×3. Do not repeat these again unless something changed.
```

No LLM call is made (small models summarise badly and pay for it twice), and
between folds the prompt prefix does not change, so llama.cpp and vLLM reuse
their prompt cache instead of re-reading the whole history every turn.
Follow-up requests you typed survive verbatim. `--context trim` restores the
old keep-the-last-N-messages window.

**Loops are named in the tool result.** The loop guard uses the same detectors
as [agent-loop-bench](https://github.com/pearsonkyle/agent-loop-bench): an
identical call with an identical result three times, near-identical
arguments, an A→B→A→B cycle, or a stretch of steps that all repeat earlier
ones. Each detector checks the *result* as well as the call, so a retry that
succeeds, a test run again after an edit, or paging through a file is never
flagged. When one fires:

1. the tool result carries a `[loop]` notice naming the calls and saying what
   to do instead (from the third warning on, it also says the model may stop
   and report what is blocking it);
2. the next two requests sample 0.4 hotter, because agent-loop-bench found
   temperature, not repetition or presence penalties, gets small models out
   of loops;
3. after six warnings with no new step in between, the run stops and hands
   control back instead of spending the rest of the budget.

**Replies that repeat themselves are cut off.** If a streamed reply, its
reasoning or a tool call's arguments becomes the same span over and over,
the request is stopped right away, only the part before the repetition is
kept, and the run continues.

**Tool calls written as text still run.** Small models served without a
matching tool-call parser often answer with `{"name": "read_file",
"arguments": {...}}` or `<tool_call>...</tool_call>` as plain text. Those are
parsed when the name is one of the offered tools.

## Repo index (`/init`)

Type `/init` in the REPL (or pass `--init`) to build a hierarchical JSON
index of the repo under `.squishy/index.json`. Inspired by PageIndex: no
embeddings, no vector DB — just a tree that mirrors directories and files,
plus top-level symbols extracted with `ast` (Python) or a regex fallback
(JS/TS/Go/Rust/C/Java/Ruby/...).

- Module docstrings and header comments become summaries for free.
- Files without any docstring get one LLM-generated sentence each, capped
  at `--index-concurrency` parallel calls and `max_tokens_per_index`
  (default 100k total tokens).
- Rebuilds are incremental: unchanged files reuse their prior summary by
  file hash. Deleted files drop out; new files are summarized.
- Pass `--no-summaries` to skip the LLM entirely (offline-friendly).
Once an index exists, the `recall(query=...)` tool surfaces ranked
matches (path + summary + line range) so the model can pick the right
module without walking the tree. A compact index header is injected into
the system prompt, and squishy nudges you when the index is stale.

## Code graph (`/init`, Python)

The same `/init` also writes `.squishy/graph.json`: every Python file,
class, function and method, plus the `contains` / `imports` / `calls` /
`inherits` edges between them, stored in both directions.

The index answers *where does this live*. The graph answers the questions
that otherwise cost a crawl:

| Tool | Answers |
|------|---------|
| `explore(query)` | The symbol's source, its callers and callees, its subclasses, and its impact radius — in one call |
| `impact_of(symbol)` | Everything that transitively depends on it, before you change shared code |
| `repo_map()` | Every file with its classes and functions, for orientation |

`recall` ranks by names and by docstring text together, so a description of
behaviour works there too. When no symbol name matches, `explore` searches docstrings and identifier
words instead ("which class detects a stream repeating itself"), shows the
best match and names the others. Caller lists name production code and only
count tests.

`explore` is deliberately one strong tool rather than three weak ones: a
single call covers the whole first phase of a bug fix. The graph tools stay
out of the tool schema entirely when no graph exists, so the model is never
offered a tool that can only answer "run /init first".

`--tools graph` is a narrow profile — shell, file primitives and `explore`
— for models that do better with a small schema.

Command output too long for one result is saved in full to a temp file that the
model can search or read, so it never has to rerun a command to see the rest.

## Git worker

`examples/git_worker.py` runs a task in a throwaway worktree and commits the
result to a new branch, leaving your checkout alone:

```bash
python examples/git_worker.py ~/code/app "fix the failing test" \
    --branch agent/fix-test --check "pytest -q"
```

Exit codes, sandboxing and limits: [getting started](docs/getting-started.md#git-worker).

## Permission modes

Three modes; Shift+Tab cycles the first two during a session:

| Mode | Reads | Writes / Edits | Shell |
|------|-------|----------------|-------|
| `edits` *(default)* | auto | auto | asks first |
| `yolo` | auto | auto | auto |
| `bench` | auto | auto | auto, web tools removed (evaluation harnesses only) |

Start with `--edits` or `--yolo`.

## Python API

`Squishy` is the programmatic surface — use it from scripts, tests, or benchmark harnesses:

```python
import asyncio
from squishy.api import Squishy

async def main():
    async with Squishy(
        model="local-model",
        base_url="http://localhost:1234/v1",
        permission_mode="yolo",
        request_timeout=120.0,
        max_retries=4,
    ) as sq:
        result = await sq.run(
            "Fix the TypeError in app.py",
            working_dir="/tmp/repo",
            timeout=300,                 # overall task timeout
            on_text=lambda chunk: print(chunk, end=""),
            on_event=lambda ev: print(ev),   # structured lifecycle events
        )
        print(result.success, result.files_edited, result.turns_used)

asyncio.run(main())
```

`TaskResult` fields: `success`, `final_text`, `turns_used`, `tokens_used`, `files_created`, `files_edited`, `commands_run`, `elapsed_s`, `error`, `messages`, `plan_state`.

Ergonomics:

- **Config precedence** — connection defaults (`model`, `base_url`, `api_key`)
  fall back to the same env vars the CLI uses (`SQUISHY_MODEL`,
  `SQUISHY_BASE_URL`/`OPENAI_BASE_URL`, `SQUISHY_API_KEY`/`OPENAI_API_KEY`).
  An explicit argument always wins.
- **Per-run mode** — pass `permission_mode=` to `run()`/`chat()` to override the
  facade's mode for a single call (e.g. plan one task, then execute the next).
- **`on_text`** — streamed assistant text chunks. May be sync or async;
  exceptions are logged, not swallowed.
- **`on_event`** — structured lifecycle events as dicts: `{"type": "turn",
  "turn": n}`, `{"type": "tool", "name", "args", "success"}`, `{"type": "done",
  "success", "turns"}`. May be sync or async.

### Error model

Typed exceptions from `squishy.errors`:

- `LLMError` — LLM call failed after retries (connection / timeout / 5xx / rate-limit exhaustion).
- `AgentTimeout` — overall task timeout exceeded.
- `AgentCancelled` — caller cancelled the task.
- `BenchError` — benchmark harness setup/execution error.

## Benchmarks

How squishy's pass rate, turns and token use compare with Pi, OpenCode,
mini-swe-agent and goose on the same local model: [docs/benchmarks.md](docs/benchmarks.md).

`squishy-bench` runs SWE-bench instances or Terminal-bench tasks concurrently with a live LLM.

### SWE-bench

```bash
squishy-bench swe \
  --instances SWE-bench_Lite.jsonl \
  --model local-model \
  --model-name squishy-local \
  --output predictions.jsonl \
  --workspace-root ./_swe_workspaces \
  --concurrency 4 \
  --task-timeout 900
```

Emits a predictions JSONL compatible with the upstream SWE-bench harness:

```bash
python -m swebench.harness.run_evaluation \
  --predictions_path predictions.jsonl \
  --dataset_name princeton-nlp/SWE-bench_Lite
```

The bench prompt uses an **action-biased workflow**: the agent is instructed
to attempt an `edit_file` fix within its first 5 tool calls rather than
spending excessive turns on exploration. Stuck detection nudges the agent
after 3 turns with no file mutations.

### Terminal-bench

Tasks adapted from [Terminal-Bench 2.0](https://github.com/harbor-framework/terminal-bench)
(file ops, data processing, regex, algorithmic puzzles, etc.).

Task schema (JSONL or JSON array):

```json
{
  "id": "task-001",
  "description": "Create fib.py that prints fib(10).",
  "setup": ["pip install -q pytest"],
  "verify": "python fib.py | grep -q '^55$'",
  "files": {"README.md": "..."},
  "timeout": 300
}
```

A curated mini set (`terminal_bench_mini.jsonl`, 8 tasks) is included for quick
validation:

```bash
squishy-bench term \
  --tasks terminal_bench_mini.jsonl \
  --model qwen-3-coder \
  --base-url http://vadc-dla17:10200/v1 \
  --api-key sk-no-key-required \
  --output results.jsonl \
  --concurrency 1
```

Each task runs in a fresh temp workspace, the verify shell is scored pass/fail
by exit code, and results include the transcript, plan state, setup/verify
command output, and a workspace snapshot.

### Custom harness

`squishy.bench.runner.run_batch` gives you an async batch runner with bounded concurrency, per-task timeout, and a streaming JSONL writer — use it to build your own harness over the `Squishy` facade.

## Tools

| Tool | Purpose |
|------|---------|
| `read_file` | Read with offset/limit |
| `write_file` | Full-file write (rejects existing files >100 lines — use `edit_file`) |
| `edit_file` | Exact-string replacement with unified-diff preview |
| `list_directory` | Gitignore-aware listing |
| `search_files` | Regex search via ripgrep if available, Python `re` otherwise |
| `glob_files` | Recursive file finding by glob pattern (e.g. `**/*.py`) |
| `recall` | Ranked lookup in the `/init` index — path, lines, summary |
| `explore` | One-call code answer from the `/init` graph — source, callers, callees, impact |
| `impact_of` | Everything that transitively depends on a symbol |
| `repo_map` | Every file with its classes and functions |
| `run_command` | Shell execution, sandboxed in Docker when `--sandbox` and Docker are available |
| `plan_task` | Create a structured task plan (plan mode) |
| `update_plan` | Update plan step status (plan/edits mode) |
| `get_plan` | Retrieve the current plan |
| `save_note` | Persist key-value notes across conversation turns |
| `show_diff` | Display current workspace changes as a unified diff |

## Agent quality patterns

Safety and quality patterns ported from ATLAS and little-coder:

- **Conversation trim** to `system + first_user + last N` messages (configurable via `max_history_messages`).
- **LLM-based context compaction**: when token usage exceeds 70% of the context window, old messages are summarized via a single LLM call, preserving semantically anchored messages (failed tests, successful edits, search results).
- **Quality monitoring** (`quality.py`): heuristic checks run after every assistant turn in bench/yolo modes:
  - Hallucinated tool names (tool not in registry)
  - Repeated identical tool calls (same name + args as previous turn)
  - Malformed tool arguments (JSON parse failures)
  - Excessive same-file re-reads (3+ times in last 8 turns)
  - On detection, a targeted correction message is injected (up to 2 retries).
  - If the agent enters a verification loop after making edits, it is force-finished with success.
- **Stuck detection**: after 3 consecutive turns with no file mutations (bench mode), an escalating nudge pushes the agent to attempt an edit immediately.
- **Error loop breaker**: 8 consecutive tool failures → stop.
- **Semantic anchoring**: failed commands, successful edits, and search results are tagged to survive history trimming.
- **Write-file guard**: rejects `write_file` on existing files >100 lines, forces the model to use `edit_file`.
- **Tool output truncation**: head+tail strategy (60% head + 30% tail) preserves both the start and end of large outputs.
- **Docker sandbox** for `run_command` when Docker is on PATH (enable with `--sandbox`).

## Async + retries

- Every module is fully async (`asyncio`). The REPL uses `prompt_toolkit.PromptSession.prompt_async`; tools call `asyncio.create_subprocess_exec`; the client is `openai.AsyncOpenAI`.
- Transient LLM errors (timeout, connection reset, 429, 5xx) are retried with exponential backoff via `tenacity`. The SDK's built-in retries are disabled to avoid double-counting.
- Task-level `asyncio.timeout` wraps each user turn; `CancelledError` is re-raised as `AgentCancelled` for clean caller semantics.

## Tests

```bash
pip install -e '.[dev]'
pytest -q
```

280 tests covering tools, agent loop, quality monitoring, context compaction, permissions, index, benchmarks, and the API facade. Smoke tests that hit a real endpoint are marked `@pytest.mark.smoke` and skipped by default.

## Layout

```
squishy/
  api.py          # Squishy facade (programmatic API)
  agent.py        # async agent loop + safety patterns
  client.py       # AsyncOpenAI wrapper + retries (only network module)
  cli.py          # REPL + Shift+Tab mode cycling
  config.py       # env vars, permission modes, tuning knobs
  context.py      # project detection, system prompt, history trim, LLM compaction
  display.py      # rich terminal output
  errors.py       # typed exception hierarchy
  quality.py      # response quality monitoring (degenerate loop detection)
  plan_state.py   # plan lifecycle management
  tool_restrictions.py  # per-mode tool allowlists + shell command validation
  bench/
    runner.py         # async batch runner + JSONL writer
    swebench.py       # SWE-bench harness (action-biased prompt)
    terminalbench.py  # Terminal-bench harness
    cli.py            # squishy-bench entry point
  index/
    model.py          # Node / Index / IndexMeta dataclasses
    walker.py         # repo walk + SKIP_DIRS + .gitignore + cap
    ast_py.py         # Python symbol extraction (stdlib ast)
    ast_generic.py    # regex fallback for JS/TS/Go/Rust/C/...
    build.py          # assembles tree; incremental hash-based reuse
    summarize.py      # optional LLM summaries with concurrency + budget
    staleness.py      # mtime-based freshness check
    store.py          # save/load .squishy/index.json
  tools/
    base.py       # Tool, ToolResult, ToolContext dataclasses
    fs.py         # 6 filesystem tools (read, write, edit, list, search, glob)
    recall.py     # lexical index lookup
    shell.py      # run_command (async, optional Docker sandbox)
    plan.py       # plan_task, update_plan, get_plan
    scratchpad.py # save_note, show_diff
    __init__.py   # registry + dispatch + permission gate
tests/
  test_tools_fs.py
  test_tools_shell.py
  test_parsing.py
  test_context.py
  test_agent_loop.py       # scripted FakeClient
  test_permissions.py
  test_api.py              # Squishy facade
  test_bench.py            # runner + terminal-bench
  test_retry.py            # client retry / error translation
  test_quality.py          # quality monitoring checks
  test_cli.py
  test_plan_tools.py
  test_plan_mode_e2e.py
  test_change_tracking.py
  test_edge_cases.py
  test_token_counting.py
  test_tool_context_state.py
  test_context_loading.py
  test_file_browser.py
  test_index_walker.py
  test_index_ast_py.py
  test_index_build.py
  test_index_store.py
  test_index_summarize.py
  test_index_staleness.py
  test_index_optimize.py
  test_recall_tool.py
  test_live_api.py         # @pytest.mark.smoke (skipped by default)
```

## License

MIT License. See [LICENSE](LICENSE).
