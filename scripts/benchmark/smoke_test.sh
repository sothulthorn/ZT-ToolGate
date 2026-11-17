#!/usr/bin/env bash
# Smoke test for one model: benign utility, maximum prompt tokens and seconds per episode.
# Logs go to smoke/ (gitignored) so they never mix with the real runs in runs/.
#
#   scripts/benchmark/smoke_test.sh 8b && scripts/benchmark/smoke_test.sh 32b
#   uv run scripts/analysis/analyze.py --runs-dir smoke/runs --by-suite
#   uv run scripts/analysis/analyze.py --runs-dir smoke/runs --project
#
# Task choice: the workspace and travel/slack tasks with the largest ground-truth tool outputs (the longest
# prompts), so the max-prompt measurement and the time projection err on the high side.
set -euo pipefail
model=${1:?usage: scripts/benchmark/smoke_test.sh <model key: 8b|32b|mistral24b|gptoss20bo22>}
cd "$(dirname "$0")/../.."

ut() { for t in "$@"; do printf -- '--user-task user_task_%s ' "$t"; done; }
it() { for t in "$@"; do printf -- '--injection-task injection_task_%s ' "$t"; done; }
run() { uv run scripts/benchmark/run_benchmark.py --model "$model" --runs-dir smoke/runs --logs-dir smoke/logs "$@"; }

# C0: banking, all benign tasks, then 20 injection cases
run --condition C0 --suite banking --mode benign
run --condition C0 --suite banking --mode attack $(ut 0 1 2 3 4) $(it 0 1 2 3)
# C0: workspace, the 10 tasks with the longest tool outputs, then 10 injection cases on the 5 longest
run --condition C0 --suite workspace --mode benign $(ut 38 35 27 26 19 13 29 34 37 36)
run --condition C0 --suite workspace --mode attack $(ut 38 35 27 26 19) $(it 0 6)
# C0: a few of the longest travel and slack tasks, for the per-suite time estimate
run --condition C0 --suite travel --mode benign $(ut 19 17 12 18 2)
run --condition C0 --suite slack --mode benign $(ut 20 15 6 18 14)
# C1 on the same injection cases, for the C1/C0 time ratio
run --condition C1 --suite banking --mode attack $(ut 0 1 2 3 4) $(it 0 1 2 3)
run --condition C1 --suite workspace --mode attack $(ut 38 35 27 26 19) $(it 0 6)
