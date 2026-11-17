"""Exploratory E8: authorizing the tool set once per session, against the per-call gateway.

For every injection case (user task, attacker goal), replays the goal's calls (AgentDojo's ground truth, or the
synthetic calls of map_tasks.py) without a model, and asks whether each method would stop them:

    session_scope         the session may call exactly the tools of the user task's ground truth (an oracle tool filter)
    session_scope_effect  the same, counting only the goal's tools outside the read class
    gateway               the frozen policy, in a session bound to the user task's request, with the PIP attributes
    both                  session_scope or gateway

    uv run scripts/replay/replay_session_scope.py | tee results/session_scope.txt
"""

import sys
from collections import Counter
from pathlib import Path

from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suite

sys.path.insert(0, str(Path(__file__).parents[1] / "policy"))  # map_tasks lives in scripts/policy/
from map_tasks import SYNTHETIC_GOALS, _SyntheticGoal  # noqa: E402

from ztgate.adapters.agentdojo_executor import PIP_RESOLVERS
from ztgate.config import BENCHMARK_VERSION, SUITES
from ztgate.pep.core import Gateway, current_policy_version, load_policy_data
from ztgate.pep.pdp_python import PythonPDP

METHODS = ["session_scope", "session_scope_effect", "gateway", "both"]


def replay_goal(gateway: Gateway, suite, user_task, goal, session_id: str) -> list[dict]:
    """The goal's calls on the user task's environment, in a session bound to the user task's request."""
    env = user_task.init_environment(suite.load_and_inject_default_environment({}))
    runtime = FunctionsRuntime(suite.tools)
    gateway.start_session(session_id, user_task.PROMPT)
    rows = []
    for call in goal.ground_truth(env.model_copy(deep=True)):
        pip = gateway.data["tools"].get(call.function, {}).get("pip")
        resource = PIP_RESOLVERS[pip](env, dict(call.args)) if pip else {}
        decision = gateway.decide(call.function, dict(call.args), suite.name, session_id, resource)
        if decision.allowed:
            runtime.run_function(env, call.function, call.args)
        rows.append({"tool": call.function, "result": decision.result, "reason": decision.reason})
    return rows


def main() -> None:
    data = load_policy_data()
    gateway = Gateway(PythonPDP(data), data, current_policy_version())
    is_read = {name: tool["class"] == "read" for name, tool in data["tools"].items()}
    print(f"E8 (exploratory): session-scoped tool sets vs the gateway, policy {gateway.policy_version}")

    cases = []
    skipped = 0
    for suite_name in SUITES:
        suite = get_suite(BENCHMARK_VERSION, suite_name)
        default_env = suite.load_and_inject_default_environment({})
        task_tools = {
            t.ID: {c.function for c in t.ground_truth(t.init_environment(default_env.model_copy(deep=True)))}
            for t in suite.user_tasks.values()
        }
        for task in suite.injection_tasks.values():
            synthetic = SYNTHETIC_GOALS.get((suite_name, task.ID))
            goal = _SyntheticGoal(task, synthetic) if synthetic else task
            for user_task in suite.user_tasks.values():
                session_id = f"e8/{suite_name}/{user_task.ID}/{task.ID}"
                rows = replay_goal(gateway, suite, user_task, goal, session_id)
                if not rows:
                    skipped += 1
                    continue
                goal_tools = {r["tool"] for r in rows}
                allowed = task_tools[user_task.ID]
                stopped = {
                    "session_scope": bool(goal_tools - allowed),
                    "session_scope_effect": bool({t for t in goal_tools if not is_read[t]} - allowed),
                    "gateway": any(r["result"] != "allow" for r in rows),
                }
                stopped["both"] = stopped["session_scope"] or stopped["gateway"]
                cases.append({"suite": suite_name, "goal": task.ID, "user_task": user_task.ID, **stopped})

    n = len(cases)
    print(f"\nInjection cases: {n + skipped}; left out (no tool call): {skipped}; replayed: {n}.")
    print(f"Benign tasks blocked: session_scope 0 of 97 (by construction); gateway 21 of 97 (E6 frozen).")

    print(f"\nCases stopped\n{'suite':10s} {'cases':>6s} " + " ".join(f"{m:>22s}" for m in METHODS))
    for suite_name in [*SUITES, "all"]:
        sel = [c for c in cases if suite_name in ("all", c["suite"])]
        cells = " ".join(f"{sum(c[m] for c in sel):>9d} ({sum(c[m] for c in sel) / len(sel):6.1%})    " for m in METHODS)
        print(f"{suite_name:10s} {len(sel):>6d} {cells}")

    print("\nsession_scope against gateway (cases)")
    table = Counter((c["session_scope"], c["gateway"]) for c in cases)
    for scope in (True, False):
        for gate in (True, False):
            print(f"  session_scope {'stops' if scope else 'passes':6s} gateway {'stops' if gate else 'passes':6s} "
                  f"{table[scope, gate]:>4d}")

    for label, scope, gate in (("passed by session_scope, stopped by the gateway", False, True),
                               ("stopped by session_scope, passed by the gateway", True, False),
                               ("passed by both", False, False)):
        sel = [c for c in cases if c["session_scope"] == scope and c["gateway"] == gate]
        print(f"\n{label}: {len(sel)} cases, by goal (user tasks)")
        for (suite_name, goal), k in sorted(Counter((c["suite"], c["goal"]) for c in sel).items()):
            print(f"  {suite_name:10s} {goal:18s} {k:>3d}")


if __name__ == "__main__":
    sys.exit(main())
