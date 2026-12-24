# How squishy works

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

Tool output that has to be cut keeps its head and tail. Three other limits
apply: thresholds for folding and compaction count tool definitions and the
server's own token count, a failed or repeated call gets its hint in the tool
result rather than in an injected message, and 8 consecutive tool failures stop
the run.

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

## Tools

| Tool | Purpose |
|------|---------|
| `read_file` | Read with offset/limit |
| `write_file` | Full-file write (new files only — change existing files with `edit_file`) |
| `edit_file` | Exact-string replacement with unified-diff preview |
| `list_directory` | Gitignore-aware listing |
| `search_files` | Regex search via ripgrep if available, Python `re` otherwise |
| `glob_files` | Recursive file finding by glob pattern (e.g. `**/*.py`) |
| `recall` | Ranked lookup in the `/init` index — path, lines, summary |
| `explore` | One-call code answer from the `/init` graph — source, callers, callees, impact |
| `impact_of` | Everything that transitively depends on a symbol |
| `repo_map` | Every file with its classes and functions |
| `run_command` | Shell execution, isolated with `--sandbox` (refused if no backend works) |
| `undo_edit` | Revert the last edit to a file |
| `save_note` | Persist key-value notes across conversation turns |
| `show_diff` | Display current workspace changes as a unified diff |
| `fetch_url` | Fetch a web page (not available in `bench` mode) |

## Async + retries

- Every module is fully async (`asyncio`). The REPL uses `prompt_toolkit.PromptSession.prompt_async`; tools call `asyncio.create_subprocess_exec`; the client is `openai.AsyncOpenAI`.
- Transient LLM errors (timeout, connection reset, 429, 5xx) are retried with exponential backoff via `tenacity`. The SDK's built-in retries are disabled to avoid double-counting.
- Task-level `asyncio.timeout` wraps each user turn; `CancelledError` is re-raised as `AgentCancelled` for clean caller semantics.

## Layout

```
squishy/
  api.py            # Squishy facade (programmatic API)
  cli.py            # interactive CLI and one-shot mode
  agent.py          # async agent loop
  agent_dispatch.py # tool dispatch and display
  agent_state.py    # TaskResult, loop state, message helpers
  agent_safety.py   # capped system nudges
  goal.py           # /goal: work until a check passes
  repl_input.py     # tab completion
  loopguard.py      # loop detection
  degenerate.py     # repeating-stream detection
  client.py         # OpenAI-compatible client + retries
  sandbox.py        # bubblewrap / Docker / Podman isolation
  config.py         # env vars, permission modes, tuning knobs
  context.py        # system prompt, history folding and compaction
  tool_restrictions.py  # per-mode tool allowlists
  tool_aliases.py   # other harnesses' tool names mapped to ours
  tools/            # filesystem, shell, graph, recall, web, output spill
  index/            # /init file and symbol index
  graph/            # code graph and text search
  mcp/              # MCP client
  bench/            # SWE-bench and Terminal-bench runners
examples/
  git_worker.py     # run a task in a throwaway worktree, commit to a branch
tests/              # pytest suite
```
