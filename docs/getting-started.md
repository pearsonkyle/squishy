# Getting started

squishy is a coding agent for models you run yourself. It needs three things:
Python 3.11 or newer, git, and an OpenAI-compatible server with a model that
can call tools.

- [Install](#install)
- [Start a model server](#start-a-model-server)
- [Command line](#command-line)
- [Python API](#python-api)
- [Git worker](#git-worker)
- [Troubleshooting](#troubleshooting)

## Install

```bash
pip install git+https://github.com/pearsonkyle/squishy
# or, as an isolated command-line tool
pipx install git+https://github.com/pearsonkyle/squishy
```

To work on squishy itself, or to run the examples:

```bash
git clone https://github.com/pearsonkyle/squishy
cd squishy
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
pytest -q
```

Optional: [ripgrep](https://github.com/BurntSushi/ripgrep) for faster search,
and [bubblewrap](https://github.com/containers/bubblewrap) (Linux), Docker or
Podman for `--sandbox`.

## Start a model server

Any one of these works. With llama.cpp:

```bash
llama-server -m model.gguf -c 16384 --jinja --port 8080
```

`--jinja` turns on tool calling. Some GGUF files also need
`--chat-template-file` with the template from their model card.

LM Studio, Ollama and vLLM work the same way through their OpenAI-compatible
endpoints. squishy looks for a server on the usual local ports; to point it at
one yourself, set these (the command line also reads them from a `.env` file):

```bash
export SQUISHY_BASE_URL=http://localhost:8080/v1
export SQUISHY_MODEL=my-model        # the CLI can detect this; scripts should set it
export SQUISHY_API_KEY=...           # only if your server asks for one
```

## Command line

Run it from the root of the project you want to work on:

```bash
cd ~/code/my-project
squishy                                  # interactive
squishy -m "fix the failing test"        # one task, then exit
echo "explain app.py" | squishy          # from a pipe
squishy --small                          # smaller tool set and replies, for 1-8B models
```

A real one-shot run with Gemma 4 E4B Coder on a 4-core CPU (6 turns, 84 s):

![squishy finding and fixing a failing test](images/cli-fix-a-test.png)

By default squishy asks before it runs a shell command, so a pipe or CI job
needs `--yolo`, which runs everything without asking.

> **`--yolo` is not sandboxed.** Commands run with your permissions. Use it in
> a repository under git, and use `--sandbox` or a disposable machine for code
> you do not trust.

### Sandbox

`--sandbox` isolates shell commands with the first of these that works:
bubblewrap, Docker, Podman. **If none does, squishy exits with an error**; it
never falls back to running on your machine. On Debian or Ubuntu:
`sudo apt install bubblewrap`. On macOS, use Docker or Podman.

A sandboxed command has no network, can write only to the working directory
(`.git` is read-only, so it cannot commit), and sees `/tmp` scripts that squishy
wrote but not files that earlier commands left in `/tmp`. With bubblewrap it
uses the tools installed under `/usr`; with Docker or Podman it uses the image
(`SQUISHY_SANDBOX_IMAGE`, default `python:3.11-slim`), and setting your own
image rules bubblewrap out. Toolchains under your home directory (pyenv, nvm,
conda) are not visible to bubblewrap. The sandbox covers shell commands only,
not MCP servers.

In the REPL:

| | |
|---|---|
| `/init` | index the repository so `recall` and `explore` work |
| `/goal <text> --check <cmd>` | keep working until the command passes ([goals](#goals)) |
| `/status` | model, mode, context use and goal |
| `/context` | what is filling the context window |
| `/compact` | fold old steps now |
| `/help` | all commands |
| `@path` | attach a file to your message |
| `!cmd` | run a shell command yourself |
| Shift+Tab | switch permission mode |

For a large project, index it first: `squishy --init --no-summaries` builds
`.squishy/` without calling the model. Add `.squishy/` to your `.gitignore`.

Type `/` for command completion and `@` to complete a file name. Up-arrow
recalls earlier input (kept in `~/.squishy/history`). Ctrl-C clears the line;
press it twice to exit.

### Goals

```
/goal fix the failing tests --check python -m pytest -q
```

squishy works, runs the check, and if it fails sends the output back and keeps
going. **The check decides when the goal is met, not the model.** It stops after
5 rounds, or sooner if the check output does not change. `/goal` shows the
goal, `/goal clear` drops it. Without `--check` the goal is only kept in view
of the model. The check runs without asking, inside the sandbox if you use one.

For scripts and CI, the exit status is 0 if the goal was met and 1 if not:

```bash
squishy --yolo --goal "fix the failing tests" --check "python -m pytest -q"
```

### Context and auto-compaction

This is automatic. Past 60% of the window the oldest steps are folded into a
one-line-per-step ledger (no model call); if that is not enough and use passes
70%, the model summarises. You see `↯ context folded: …` when it happens, the
goal survives it, and `/compact` folds on demand.

## Python API

Save as `fix.py`, set the variables above, and run `python fix.py`:

```python
import asyncio
import os

from squishy.api import Squishy


async def main() -> None:
    async with Squishy(model=os.environ["SQUISHY_MODEL"]) as squishy:
        result = await squishy.run(
            "Fix the failing test",
            working_dir="/path/to/repo",
            timeout=600,
        )
        print(result.final_text)
        print(result.files_edited, result.turns_used)


asyncio.run(main())
```

The API defaults to `permission_mode="yolo"`, because a script has nobody to
answer prompts, so the warning above applies. `result.success` means the run
ended normally, not that the task is correct: run your own tests.

For several messages with shared history, inside the same `async with` block:

```python
async with squishy.chat(working_dir="/path/to/repo") as session:
    await session.send("Read app.py and explain it")
    await session.send("Now add type hints")
```

### Callbacks, results and errors

`TaskResult` fields: `success`, `final_text`, `turns_used`, `tokens_used`, `files_created`, `files_edited`, `commands_run`, `elapsed_s`, `error`, `messages`.

Ergonomics:

- **Config precedence** — connection defaults (`model`, `base_url`, `api_key`)
  fall back to the same env vars the CLI uses (`SQUISHY_MODEL`,
  `SQUISHY_BASE_URL`/`OPENAI_BASE_URL`, `SQUISHY_API_KEY`/`OPENAI_API_KEY`).
  An explicit argument always wins.
- **Per-run mode** — pass `permission_mode=` to `run()`/`chat()` to override the
  facade's mode for a single call (e.g. ask in `edits`, run in `yolo`).
- **`on_text`** — streamed assistant text chunks. May be sync or async;
  exceptions are logged, not swallowed.
- **`on_event`** — structured lifecycle events as dicts: `{"type": "turn",
  "turn": n}`, `{"type": "tool", "name", "args", "success"}`, `{"type": "done",
  "success", "turns"}`. May be sync or async.

### Errors

Typed exceptions from `squishy.errors`:

- `LLMError` — LLM call failed after retries (connection / timeout / 5xx / rate-limit exhaustion).
- `AgentTimeout` — overall task timeout exceeded.
- `AgentCancelled` — caller cancelled the task.
- `BenchError` — benchmark harness setup/execution error.

## Git worker

[`examples/git_worker.py`](../examples/git_worker.py) turns squishy into an
unattended worker: give it a repository and a task, and it leaves a branch.

```mermaid
flowchart LR
    A[new branch in a throwaway worktree] --> B[squishy does the task] --> C[your check command] --> D[commit] --> E[you review]
```

From a clone of squishy:

```bash
python examples/git_worker.py ~/code/my-project "fix the failing test" \
    --branch agent/fix-test --check "python3 -m unittest"

git -C ~/code/my-project diff HEAD...agent/fix-test   # review, then merge or delete
```

| Exit status | Meaning |
|---|---|
| 0 | committed, and the check passed (if one was given) |
| 1 | committed, but the check failed; the subject starts with `[check failed]` |
| 2 | nothing changed, or the request was invalid |

It never pushes, never touches your checkout, and skips git hooks. The
worktree is cut from the last commit, so uncommitted changes are not included.
If the run stops with an error, nothing is kept.

A worktree is **not** a sandbox. With `--sandbox` the agent's shell commands
and your `--check` both run in the [sandbox](#sandbox), and the worker refuses
to start if none is available. The check must work with the tools the sandbox
has.

To run it from CI or a queue, call the script (or import `run_worker`) on a
machine that can reach your model server, then push the branch and open a pull
request with your own tools.

## Troubleshooting

| Symptom | Fix |
|---|---|
| "Connection error" after several retries | start the server, or set `SQUISHY_BASE_URL`, including `/v1` |
| the model describes tool calls instead of making them | start llama.cpp with `--jinja`, or use the model's chat template |
| shell commands are "refused: user approval required (no TTY)" | add `--yolo`, or use `permission_mode="yolo"` |
| context fills quickly | `--small`, or a larger `-c` on the server |
| answers are erratic | use the sampling from the model card (`--temperature`, `--top-p`, `--top-k`) |
