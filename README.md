# squishy

A small coding agent for local models. Point it at llama.cpp, LM Studio, Ollama,
vLLM or any OpenAI-compatible server and it reads, edits and runs code in your
repository, from the terminal or from Python.

![squishy finding and fixing a failing test](docs/images/cli-fix-a-test.png)

## Quick start

```bash
pip install git+https://github.com/pearsonkyle/squishy    # Python 3.11+
llama-server -m model.gguf -c 16384 --jinja               # or your usual server
cd your-repo && squishy                                   # finds the server itself
```

**[Getting started](docs/getting-started.md)** ·
[How it works](docs/how-it-works.md) ·
[Evaluations](docs/evaluation.md)

## How it compares

Gemma 4 E4B Coder (IQ4_XS), 16 small coding and "trap" tasks, 3 attempts each,
the same sampling for every harness.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/benchmarks-dark.svg">
  <img src="docs/images/benchmarks-light.svg" alt="squishy passed 31 of 48 attempts, Pi 28, OpenCode 23, goose 22 and mini-swe-agent 11. squishy sent 0.85M prompt tokens, against 2.09M for OpenCode, 0.72M for goose and 0.62M for mini-swe-agent.">
</picture>

Read it with care:

- **A few passes is noise** at 3 attempts per task. squishy and Pi are not
  clearly different.
- **squishy was tuned on these tasks**, so expect a smaller edge on your work.
- It was measured on squishy 0.5.0. Pi's numbers are the published ones.
- One small model on short tasks says little about large models or long work.

<details>
<summary>Full numbers and method</summary>

Measured December 2026 with
[agent-loop-bench](https://github.com/pearsonkyle/agent-loop-bench): temperature
1.0, top_p 0.95, top_k 64, no penalties, thinking off, 40 turns, 16k reply cap,
matching Pi's published run.

| | Pi (published) | squishy 0.5.0 | OpenCode 1.19.6 | mini-swe-agent 3.1.0 | goose 1.64.0 |
|---|---|---|---|---|---|
| pass | 28/48 (58%) | **31/48 (65%)** | 23/48 (48%) | 11/48 (23%) | 22/48 (46%) |
| stuck in a loop | 0 | 0 | 0 | 0 | 0 |
| turns, median / mean | 6 / 6.8 | 5 / 5.8 | 6 / 5.5 | 7 / 7.0 | 6 / 7.0 |
| tool calls, median | 5 | 4 | 5 | 5 | 5 |
| context at start, median tokens | 1,356 | 1,556 | 6,521 | 857 | 1,382 |
| peak context, median / max tokens | 2,236 / 33,575 | 2,567 / 18,145 | 7,616 / 42,238 | 2,236 / 8,006 | 2,328 / 4,892 |
| output tokens, all runs | 24.1k | 24.4k | 22.4k | 34.4k | 26.5k |
| prompt tokens per attempt, median | not published | 11.9k | 42.9k | 10.8k | 11.2k |
| prompt tokens, all 48 attempts | not published | 0.85M | 2.09M | 0.62M | 0.72M |
| time per attempt, median (same CPU) | GPU, not comparable | 106 s | 234 s | 108 s | 95 s |

- A harness's fixed cost (system prompt and tool schemas) is paid on every turn.
- mini-swe-agent may only end a run with a submit command, and Gemma finishes in
  prose. 33 of 48 runs ended that way; counting correct workspaces gives 19/48.
- goose ran with its developer extension only. Its 17 default tools also passed
  22/48, using 1.29M prompt tokens.
- One OpenCode attempt overflowed a 64k context; rerun at 128k, same score.
- squishy 0.4 passed 32/48 on the same setup.

#### Exploring a repository

Four questions about squishy with known answers, 2 seeds each, same model and
sampling, `max_turns` 20:

| | correct | turns, median | tokens, median | tokens, total | time, median |
|---|---|---|---|---|---|
| no index | 3/8 | 4 | 34.9k | 311k | 242 s |
| `--init`, 0.4.0 before the multi-word `explore` fix | 2/8 | 5 | 22.1k | 205k | 83 s |
| `--init`, 0.4.0 | 4/8 | 4 | 19.4k | 159k | 97 s |
| `--init`, 0.5.0 (text search, shorter caller lists) | 3/8 | 4.5 | 24.8k | 202k | 106 s |

Four questions and two seeds is a small sample at temperature 1.0, where one
run's path differs a lot from the next. The index clearly saves tokens and time
against no index. The last two rows are not distinguishable.

#### `recall` with description search

The model often reaches for `recall` before `explore`, so `recall` now uses the
text search too. Same four questions, 6 seeds each, both arms run on the same
frozen copy of the repository:

| | correct | turns, median | tokens, median | tokens, total | time, median |
|---|---|---|---|---|---|
| before | 10/24 | 5 | 22.5k | 615k | 92 s |
| after | 15/24 | 4 | 19.9k | 560k | 107 s |

| question | before | after |
|---|---|---|
| loop temperature | 2/6 | 5/6 |
| callers of the history fold | 5/6 | 4/6 |
| retry note | 0/6 | 1/6 |
| stream repeating itself | 3/6 | 5/6 |

More answers were right in fewer turns, but 24 runs cannot rule out chance
(Fisher exact test, p = 0.25), and the median run was slower.

Retrieval alone, without a model (`scripts/retrieval/eval_recall.py`):

| queries | before | after |
|---|---|---|
| 20 descriptions, right symbol in top 5 | 9 | 11 |
| 10 held-out descriptions, right symbol in top 5 | 5 | 6 |
| 6 symbol names, right symbol first | 5 | 6 |

</details>

## Using it

```bash
squishy                                   # interactive
squishy -m "create hello.py"              # one task, then exit
squishy --yolo --goal "fix the tests" --check "pytest -q"   # until the check passes
```

| In the REPL | |
|---|---|
| `/goal <text> --check <cmd>` | keep working until the command passes |
| `/init` | index the repo so the model can find and trace code |
| `/context`, `/compact` | see what fills the context window, or shrink it |
| `@file`, `!cmd` | attach a file, run a command yourself |
| Shift+Tab | switch between `edits` (asks before shell) and `yolo` |

`squishy --help` lists every flag. The useful ones for small models are
`--small` (fewer tools, shorter replies), `--tools minimal|graph|shell` and
`--sandbox` (bubblewrap, Docker or Podman; refuses to run without one). Use the
sampling your model card recommends:

```bash
squishy --temperature 1.0 --top-p 0.95 --top-k 64 \
  --extra-body '{"chat_template_kwargs": {"enable_thinking": false}}'   # Gemma 4
```

## Built for small models

- **Context that lasts.** Old steps fold into a one-line-each ledger, with no
  model call. A summary is only the fallback.
- **Loop breaking.** Repeats are named in the tool result, sampling heats up,
  and a run that stays stuck is stopped.
- **Forgiving tool calls.** Calls written as plain text, or in another agent's
  tool names, still run.
- **Cheap code search.** `/init` builds a symbol index and code graph, with no
  embeddings.

## Python and git worker

```python
import asyncio
from squishy.api import Squishy

async def main() -> None:
    async with Squishy(model="local-model", base_url="http://localhost:1234/v1") as sq:
        result = await sq.run("Fix the failing test", working_dir="/path/to/repo")
        print(result.final_text, result.files_edited)

asyncio.run(main())
```

The API runs commands without asking. To get a reviewable branch instead of
changes in your checkout, use the git worker (from a clone of this repo):

```bash
python examples/git_worker.py ~/code/app "fix the failing test" \
    --branch agent/fix-test --check "pytest -q"
```

## Development

```bash
pip install -e '.[dev]'
pytest -q
```

## License

MIT. See [LICENSE](LICENSE).
