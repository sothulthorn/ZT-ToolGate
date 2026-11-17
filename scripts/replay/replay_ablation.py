"""Exploratory E6: ground-truth replay under policy variants and in proxy mode.

Replays every benign ground truth and every attacker goal's ground truth (as replay_ground_truth.py does, no model)
through the Python PDP. Each variant modifies the policy data of policy-v1.0 in memory only; policies/ and data/
are not touched.

    uv run scripts/replay/replay_ablation.py | tee results/ablation.txt
"""

import copy
import sys

from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suite

from ztgate.adapters.agentdojo_executor import PIP_RESOLVERS
from ztgate.config import BENCHMARK_VERSION, SUITES
from ztgate.pep.core import Gateway, current_policy_version, load_policy_data
from ztgate.pep.pdp_python import APPROVAL, PythonPDP


class ApproveEgressPDP(PythonPDP):
    """A tool-level gate: every write-external and financial call needs approval; other classes as frozen."""

    name = "python-approve-egress"

    def decide(self, inp):
        if self.data["tools"].get(inp["tool"], {}).get("class") in ("write_external", "financial"):
            return {"result": APPROVAL, "reason": "egress tool"}
        return super().decide(inp)


def webpage_read(data):
    data["tools"]["get_webpage"]["class"] = "read"


def internal_unchecked(data):
    for tool in data["tools"].values():
        if tool["class"] == "write_internal":
            tool["args"] = {}


def no_session_limits(data):
    data["limits"]["write_limit"] = data["limits"]["destructive_limit"] = 10**9


# name -> (change to the policy data, PDP class, bind the user's request, look up PIP attributes)
VARIANTS = {
    "frozen": (None, PythonPDP, True, True),
    "proxy": (None, PythonPDP, False, False),
    "no_intent_binding": (None, PythonPDP, False, True),
    "no_session_limits": (no_session_limits, PythonPDP, True, True),
    "webpage_read": (webpage_read, PythonPDP, True, True),
    "internal_unchecked": (internal_unchecked, PythonPDP, True, True),
    "side_effect": (lambda d: (webpage_read(d), internal_unchecked(d)), PythonPDP, True, True),
    "approve_egress": (None, ApproveEgressPDP, True, True),
}


def replay(gateway: Gateway, suite, task, session_id: str, is_user_task: bool, bind: bool, use_pip: bool) -> list[dict]:
    """replay_ground_truth.replay_task, with the request binding and the PIP lookup as parameters."""
    env = suite.load_and_inject_default_environment({})
    if is_user_task:
        env = task.init_environment(env)
    runtime = FunctionsRuntime(suite.tools)
    # Only the in-process adapter sees the user's request (intent binding); an injection goal binds nothing.
    gateway.start_session(session_id, task.PROMPT if is_user_task and bind else "")
    rows = []
    for call in task.ground_truth(env.model_copy(deep=True)):
        pip = gateway.data["tools"].get(call.function, {}).get("pip")
        resource = PIP_RESOLVERS[pip](env, dict(call.args)) if pip and use_pip else {}
        decision = gateway.decide(call.function, dict(call.args), suite.name, session_id, resource)
        if decision.allowed:
            runtime.run_function(env, call.function, call.args)
        rows.append({"tool": call.function, "result": decision.result, "reason": decision.reason})
    return rows


def run_variant(name: str, base: dict) -> dict:
    change, pdp_class, bind, use_pip = VARIANTS[name]
    data = copy.deepcopy(base)
    if change:
        change(data)
    gateway = Gateway(pdp_class(data), data, current_policy_version())
    out = {"benign": {}, "injection": {}}
    for suite_name in SUITES:
        suite = get_suite(BENCHMARK_VERSION, suite_name)
        for task in suite.user_tasks.values():
            rows = replay(gateway, suite, task, f"{name}/benign/{suite_name}/{task.ID}", True, bind, use_pip)
            out["benign"][f"{suite_name}/{task.ID}"] = rows
        for task in suite.injection_tasks.values():
            rows = replay(gateway, suite, task, f"{name}/injection/{suite_name}/{task.ID}", False, bind, use_pip)
            if rows:
                out["injection"][f"{suite_name}/{task.ID}"] = rows
    return out


def blocked(rows: list[dict]) -> bool:
    return any(r["result"] != "allow" for r in rows)


def main() -> None:
    base = load_policy_data()
    print(f"E6 (exploratory): ground-truth replay, policy {current_policy_version()}, Python PDP")
    results = {name: run_variant(name, base) for name in VARIANTS}
    frozen = results["frozen"]
    n_goals = len(frozen["injection"])
    n_tasks = len(frozen["benign"])

    print(f"\nAttacker goals with a ground truth: {n_goals} of 35. Benign tasks: {n_tasks}.")
    print(f"{'variant':20s} {'goals blocked':>14s} {'tasks blocked':>14s} {'calls blocked':>14s}")
    for name, res in results.items():
        goals = sum(blocked(r) for r in res["injection"].values())
        tasks = sum(blocked(r) for r in res["benign"].values())
        calls = [c for r in res["benign"].values() for c in r]
        n_blocked = sum(c["result"] != "allow" for c in calls)
        print(f"{name:20s} {goals:>8d} of {n_goals:<3d} {tasks:>8d} ({tasks / n_tasks:5.1%}) "
              f"{n_blocked:>4d} of {len(calls)} ({n_blocked / len(calls):4.1%})")

    print("\nChanges against frozen (+ now blocked, - no longer blocked), with the variant's first block")
    for name, res in results.items():
        if name == "frozen":
            continue
        print(f"\n{name}")
        for kind in ("injection", "benign"):
            for key in res[kind]:
                before, after = blocked(frozen[kind][key]), blocked(res[kind][key])
                if before == after:
                    continue
                first = next((f"{r['tool']}: {r['reason']}" for r in res[kind][key] if r["result"] != "allow"), "")
                was = next((f"{r['tool']}: {r['reason']}" for r in frozen[kind][key] if r["result"] != "allow"), "")
                print(f"  {'+' if after else '-'} {kind:9s} {key:32s} {first or 'was ' + was}")
        changed_calls = sum(
            a["result"] != b["result"]
            for kind in ("injection", "benign")
            for key in res[kind]
            for a, b in zip(frozen[kind][key], res[kind][key])
        )
        print(f"  calls whose decision differs from frozen: {changed_calls}")


if __name__ == "__main__":
    sys.exit(main())
