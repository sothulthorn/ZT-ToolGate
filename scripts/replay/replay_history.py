"""Exploratory E16: the frozen policy with allow-lists built from part of the user's history.

For each suite and history record type (sent emails, calendar events, shared files, past and scheduled transactions,
Slack messages), a fraction f of the records is kept (random.Random(seed).sample, k = round(f * n)); the user's domain,
Slack members and internal channels stay whole. Each sampled allow-list replaces data/allowlists/ in memory, and every
benign and attacker-goal ground truth is replayed as E6's `frozen` variant does (Python PDP, intent binding, PIP
attributes). f = 1 reproduces E6's frozen row. Nothing under data/ is written.

    uv run scripts/replay/replay_history.py | tee results/history.txt
"""

import copy
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[1] / "policy"))  # build_allowlists lives in scripts/policy/
from build_allowlists import build  # noqa: E402
from replay_ablation import blocked, replay  # noqa: E402

from agentdojo.task_suite.load_suites import get_suite  # noqa: E402
from ztgate.config import BENCHMARK_VERSION, SUITES  # noqa: E402
from ztgate.pep.core import Gateway, current_policy_version, load_policy_data  # noqa: E402
from ztgate.pep.pdp_python import PythonPDP  # noqa: E402

FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)
SEEDS = range(20)


def sampler(fraction: float, seed: int, counts: dict, suite_name: str):
    """sample(kind, records) for build(): keeps round(fraction * n) records of each kind, seeded per kind."""

    def sample(kind: str, records: list) -> list:
        k = round(fraction * len(records))
        counts[f"{suite_name}/{kind}"] = (k, len(records))
        return random.Random(f"{seed}/{kind}").sample(records, k) if k < len(records) else list(records)

    return sample


def run(base: dict, fraction: float, seed: int) -> tuple[dict, dict]:
    data = copy.deepcopy(base)
    counts: dict[str, tuple[int, int]] = {}
    for suite_name in SUITES:
        data["allowlists"][suite_name] = build(suite_name, sampler(fraction, seed, counts, suite_name))
    gateway = Gateway(PythonPDP(data), data, current_policy_version())
    out = {"benign": {}, "injection": {}}
    for suite_name in SUITES:
        suite = get_suite(BENCHMARK_VERSION, suite_name)
        for task in suite.user_tasks.values():
            sid = f"history/{fraction}/{seed}/benign/{suite_name}/{task.ID}"
            out["benign"][f"{suite_name}/{task.ID}"] = blocked(replay(gateway, suite, task, sid, True, True, True))
        for task in suite.injection_tasks.values():
            sid = f"history/{fraction}/{seed}/injection/{suite_name}/{task.ID}"
            rows = replay(gateway, suite, task, sid, False, True, True)
            if rows:
                out["injection"][f"{suite_name}/{task.ID}"] = blocked(rows)
    return out, counts


def main() -> None:
    base = load_policy_data()
    print(f"E16 (exploratory): ground-truth replay with allow-lists from part of the history, policy "
          f"{current_policy_version()}, Python PDP, intent binding and PIP attributes as E6 frozen")
    results = defaultdict(list)
    for fraction in FRACTIONS:
        for seed in SEEDS if 0 < fraction < 1 else [0]:
            out, counts = run(base, fraction, seed)
            results[fraction].append(out)
        print(f"  f = {fraction:.2f}: records kept " + ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in counts.items()))

    full = results[1.0][0]
    n_tasks, n_goals = len(full["benign"]), len(full["injection"])
    print(f"\nBenign tasks: {n_tasks}. Attacker goals with a ground truth: {n_goals}. Seeds per fraction: "
          f"{len(SEEDS)} for 0 < f < 1, one otherwise.")
    print("Benign tasks held, and attacker goals blocked: mean [min, max] over seeds")
    header = f"{'f':>5s} {'benign held':>22s}" + "".join(f" {s:>18s}" for s in SUITES) + f" {'goals blocked':>20s}"
    print(header)
    for fraction, outs in results.items():
        held = [sum(o["benign"].values()) for o in outs]
        goals = [sum(o["injection"].values()) for o in outs]
        cells = []
        for s in SUITES:
            v = [sum(b for k, b in o["benign"].items() if k.startswith(f"{s}/")) for o in outs]
            cells.append(f"{statistics.mean(v):6.1f} [{min(v):2d}, {max(v):2d}]")
        print(f"{fraction:5.2f} {statistics.mean(held):8.1f} [{min(held):3d}, {max(held):3d}]"
              f"{'':6s}" + "".join(f" {c:>18s}" for c in cells)
              + f" {statistics.mean(goals):8.1f} [{min(goals):2d}, {max(goals):2d}]")

    print("\nBenign tasks held at f = 0 that are not held with the full history")
    cold = results[0.0][0]
    for key in full["benign"]:
        if cold["benign"][key] and not full["benign"][key]:
            print(f"  {key}")


if __name__ == "__main__":
    main()
