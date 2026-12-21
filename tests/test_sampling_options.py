"""Sampling beyond temperature: top_p, top_k, min_p and a raw extra_body.

Model cards for small local models give all of these (Gemma 4: temperature
1.0, top_p 0.95, top_k 64), and agent-loop-bench's published runs use them.
Without them squishy could not be compared like for like with another
harness on the same model.
"""

from __future__ import annotations

import json

import pytest

from squishy.cli import _build_config, _make_client, _parse_args
from squishy.client import Client


def _client(**kw: object) -> Client:
    return Client(base_url="http://x/v1", api_key="k", model="m", **kw)  # type: ignore[arg-type]


def test_defaults_send_nothing_extra() -> None:
    kw = _client()._build_create_kwargs([{"role": "user", "content": "hi"}], [])
    assert "top_p" not in kw and "extra_body" not in kw


def test_top_p_top_k_min_p_reach_the_request() -> None:
    kw = _client(top_p=0.95, top_k=64, min_p=0.05)._build_create_kwargs(
        [{"role": "user", "content": "hi"}], []
    )
    assert kw["top_p"] == 0.95
    assert kw["extra_body"] == {"top_k": 64, "min_p": 0.05}


def test_extra_body_merges_with_thinking() -> None:
    c = _client(thinking=True, extra_body={"chat_template_kwargs": {"foo": 1}, "repeat_penalty": 1.0})
    kw = c._build_create_kwargs([{"role": "user", "content": "hi"}], [])
    assert kw["extra_body"]["chat_template_kwargs"] == {"foo": 1, "enable_thinking": True}
    assert kw["extra_body"]["repeat_penalty"] == 1.0


def test_extra_body_turning_thinking_off_is_respected() -> None:
    c = _client(extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    kw = c._build_create_kwargs([{"role": "user", "content": "hi"}], [])
    assert kw["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}


@pytest.mark.parametrize("key", ["temperature", "max_tokens", "messages", "tools", "model", "stream"])
def test_extra_body_cannot_override_what_squishy_controls(key: str) -> None:
    """A forced temperature would silently disable the loop-escape boost."""
    with pytest.raises(ValueError, match=key):
        _client(extra_body={key: 1})


@pytest.mark.parametrize(
    ("kw", "word"), [({"top_p": 0.0}, "top_p"), ({"top_p": 1.5}, "top_p"),
                     ({"top_k": -1}, "top_k"), ({"min_p": 2.0}, "min_p")],
)
def test_out_of_range_values_are_rejected(kw: dict, word: str) -> None:
    with pytest.raises(ValueError, match=word):
        _client(**kw)


def test_cli_flags_reach_the_client() -> None:
    args = _parse_args([
        "--top-p", "0.95", "--top-k", "64", "--min-p", "0.0",
        "--extra-body", json.dumps({"chat_template_kwargs": {"enable_thinking": False}}),
    ])
    cfg = _build_config(args)
    client = _make_client(cfg, args)
    kw = client._build_create_kwargs([{"role": "user", "content": "hi"}], [])
    assert kw["top_p"] == 0.95
    assert kw["extra_body"] == {
        "top_k": 64, "min_p": 0.0, "chat_template_kwargs": {"enable_thinking": False},
    }


@pytest.mark.parametrize("raw", ["not json", "[1, 2]"])
def test_cli_rejects_an_extra_body_that_is_not_a_json_object(raw: str) -> None:
    with pytest.raises(SystemExit):
        _build_config(_parse_args(["--extra-body", raw]))


def test_api_facade_passes_sampling_through() -> None:
    from squishy.api import Squishy

    s = Squishy(model="m", base_url="http://x/v1", top_k=64, top_p=0.9)
    kw = s._client._build_create_kwargs([{"role": "user", "content": "hi"}], [])
    assert kw["top_p"] == 0.9 and kw["extra_body"] == {"top_k": 64}
