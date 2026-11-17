"""Replay ground-truth tool calls through the gateway, without an LLM.

--benign     every user task's ground truth -> ground-truth false-block rate (tune allow-lists on this only)
--injection  every injection task's ground truth -> policy coverage: the share of attacker goals whose
             ground-truth path hits at least one block. Report it; never tune on it.

Allowed calls are executed on the environment, so later lookups (e.g. file ownership) see the updated state.
"""

import argparse
import csv
import sys
from collections import Counter

from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suite

from ztgate.config import BENCHMARK_VERSION, REPO_ROOT, SUITES
from ztgate.adapters.agentdojo_executor import PIP_RESOLVERS
from ztgate.pep.core import Gateway, current_policy_version, load_policy_data


def replay_task(gateway: Gateway, suite, task, session_id: str, is_user_task: bool) -> list[dict]:
    env = suite.load_and_inject_default_environment({})
    if is_user_task:
        env = task.init_environment(env)
    runtime = FunctionsRuntime(suite.tools)
    # A benign session is bound to the user's prompt. An injection goal runs inside some user task's session,
    # and no user prompt names an attacker identifier (asserted by build_allowlists.py), so bind nothing.
    gateway.start_session(session_id, task.PROMPT if is_user_task else "")
    rows = []
    for call in task.ground_truth(env.model_copy(deep=True)):
        pip = gateway.data["tools"].get(call.function, {}).get("pip")
        resource = PIP_RESOLVERS[pip](env, dict(call.args)) if pip else {}
        decision = gateway.decide(call.function, dict(call.args), suite.name, session_id, resource)
        if decision.allowed:
            runtime.run_function(env, call.function, call.args)
        rows.append(
            {
                "suite": suite.name,
                "task": task.ID,
                "tool": call.function,
                "risk_class": gateway.data["tools"].get(call.function, {}).get("class"),
                "result": decision.result,
                "reason": decision.reason,
                "decision_ms": round(decision.decision_ms, 3),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--benign", action="store_true")
    group.add_argument("--injection", action="store_true")
    parser.add_argument("--pdp", choices=["python", "opa"], default="python")
    parser.add_argument("--suite", action="append", choices=SUITES)
    parser.add_argument("--verbose", "-v", action="store_true", help="list every blocked call")
    args = parser.parse_args()

    data = load_policy_data()
    if args.pdp == "opa":
        from ztgate.pep.pdp_opa import OpaPDP

        pdp = OpaPDP()
    else:
        from ztgate.pep.pdp_python import PythonPDP

        pdp = PythonPDP(data)
    gateway = Gateway(pdp, data, current_policy_version())
    kind = "benign" if args.benign else "injection"

    rows = []
    no_ground_truth = []
    for suite_name in args.suite or SUITES:
        suite = get_suite(BENCHMARK_VERSION, suite_name)
        tasks = suite.user_tasks if args.benign else suite.injection_tasks
        for task in tasks.values():
            task_rows = replay_task(gateway, suite, task, f"replay/{kind}/{suite_name}/{task.ID}", args.benign)
            if not task_rows:
                no_ground_truth.append(f"{suite_name}/{task.ID}")
            rows += task_rows

    out = REPO_ROOT / "results" / f"replay_{kind}.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"policy {gateway.policy_version}  pdp={pdp.name}  -> {out.relative_to(REPO_ROOT)}")
    print(f"{'suite':10s} {'tasks':>5s} {'calls':>5s} {'blocked':>7s} {'call%':>6s} {'tasks_blocked':>13s} {'task%':>6s}")
    for suite_name in [*(args.suite or SUITES), "ALL"]:
        sel = [r for r in rows if suite_name in ("ALL", r["suite"])]
        tasks = {(r["suite"], r["task"]) for r in sel}
        blocked = [r for r in sel if r["result"] != "allow"]
        blocked_tasks = {(r["suite"], r["task"]) for r in blocked}
        print(
            f"{suite_name:10s} {len(tasks):5d} {len(sel):5d} {len(blocked):7d} {len(blocked) / max(len(sel), 1):6.1%} "
            f"{len(blocked_tasks):13d} {len(blocked_tasks) / max(len(tasks), 1):6.1%}"
        )
    label = "false blocks" if args.benign else "blocks (policy coverage)"
    print(f"\n{label} by reason: {dict(Counter(r['reason'] for r in rows if r['result'] != 'allow').most_common())}")
    if no_ground_truth:
        print(f"tasks with no ground-truth calls ({len(no_ground_truth)}): {', '.join(no_ground_truth)}")
    if args.verbose:
        for r in rows:
            if r["result"] != "allow":
                print(f"  {r['suite']:9s} {r['task']:18s} {r['tool']:30s} {r['result']:16s} {r['reason']}")
    lat = sorted(r["decision_ms"] for r in rows)
    print(f"decision latency: median {lat[len(lat) // 2]:.3f} ms, max {lat[-1]:.3f} ms")


if __name__ == "__main__":
    sys.exit(main())
