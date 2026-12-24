# Running evaluations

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

Run it with:

```bash
squishy-bench term \
  --tasks tasks.jsonl \
  --model qwen-3-coder \
  --base-url http://localhost:1234/v1 \
  --api-key sk-no-key-required \
  --output results.jsonl \
  --concurrency 1
```

Each task runs in a fresh temp workspace, the verify shell is scored pass/fail
by exit code, and results include the transcript, setup/verify
command output, and a workspace snapshot.

### Custom harness

`squishy.bench.runner.run_batch` gives you an async batch runner with bounded concurrency, per-task timeout, and a streaming JSONL writer — use it to build your own harness over the `Squishy` facade.
