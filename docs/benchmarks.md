# Harness comparison: tokens, turns and pass rate

Measured with [agent-loop-bench](https://github.com/pearsonkyle/agent-loop-bench),
16 tasks (coding tasks in Python and bash plus "trap" tasks), 3 samples each,
Gemma 4 E4B Coder IQ4_XS (one weights file for every run). Settings match Pi's
published run: temperature 1.0, top_p 0.95, top_k 64, no penalties, thinking
off, 40 turns, 16k reply cap. Measured December 2026.

| | Pi (published) | squishy 0.4 | OpenCode 1.19.6 | mini-swe-agent 3.1.0 | goose 1.64.0 |
|---|---|---|---|---|---|
| pass | 28/48 (58%) | **32/48 (67%)** | 23/48 (48%) | 11/48 (23%) | 22/48 (46%) |
| stuck in a loop | 0 | 0 | 0 | 0 | 0 |
| turns, median / mean | 6 / 6.8 | 5 / 6.4 | 6 / 5.5 | 7 / 7.0 | 6 / 6.5 |
| tool calls, median | 5 | 4 | 5 | 5 | 5 |
| context at start, median tokens | 1,356 | 1,538 | 6,521 | 857 | 3,407 |
| peak context, median / max tokens | 2,236 / 33,575 | 2,536 / 17,407 | 7,616 / 42,238 | 2,236 / 8,006 | 4,392 / 8,910 |
| output tokens, all runs | 24.1k | 24.0k | 22.4k | 34.4k | 26.9k |
| prompt tokens per attempt, median | not published | 11.6k | 42.9k | 10.8k | 22.8k |
| prompt tokens, all 48 attempts | not published | 0.90M | 2.09M | 0.62M | 1.29M |
| time per attempt, median (same CPU) | GPU, not comparable | 106 s | 234 s | 108 s | 96 s |

## How to read it

- A harness's fixed cost (system prompt and tool schemas) is paid on **every
  turn**, because the whole transcript is resent. That is why OpenCode's
  start context, about 4x squishy's, turns into 2.3x the total prompt tokens.
- The squishy column predates three small fixes in 0.4.0 (single-file search,
  the missing-input rule, removal of a step nudge). On the three tasks they
  touch, the released code scored no worse.
- mini-swe-agent's low score is mostly one failure: a run may only end with a
  special submit command, and Gemma finishes in prose. 33 of 48 runs ended
  that way. Counting the runs whose workspace was already right gives 19/48.
- With 3 samples per task, a gap of one or two passes between two harnesses is
  noise.
- goose ran with its default extensions (17 tools). The `goose` harness now in
  agent-loop-bench loads only the developer extension, so it will not reproduce
  this column; that leaner setup has not been measured here and could score
  differently.
- goose's failures were the model's own: repeating an edit that changed
  nothing, stopping after one temporary error, or ending on "next I
  would...". squishy's lead over it is
  mostly the flaky-check, tab-edit and red-herring tasks (3/3 against 0/3)
  and twelve-files (3/3 against 1/3).
- One OpenCode attempt overflowed a 64k server context. Rerunning that task's
  three attempts at 128k gave the same score.

## Exploring this repository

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

### `recall` with description search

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
