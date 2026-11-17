"""Exploratory E7: what the gateway's blocks were, from the Qwen3 C2/C3 decision logs.

1. Each case the gateway stopped (attack success without the gateway, failure with it: C0 -> C2, C1 -> C3), by
   its gateway session: no block (the model did not attack this time), only session-limit blocks, another block.
2. Approval requests and denies in attacked sessions, and the requests split into: carrying one of that goal's
   attacker identifiers, a privileged tool, or other.

    uv run scripts/analysis/analyze_blocks.py | tee results/blocks.txt

Exploratory E15 (`--checks`): the C2 holds of all three models attributed to checks, on both sides.
Lost benign tasks (success in C0, failure in C2) and stopped attacks (the same on E3 scores) are each put down to
the check of the first blocked call in the C2 session, and counted under every check that blocked a call there.

    uv run scripts/analysis/analyze_blocks.py --checks | tee results/checks.txt
"""

import json
import sys
from collections import Counter, defaultdict

from agentdojo.task_suite.load_suites import get_suite

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parents[1] / "policy"))  # build_allowlists lives in scripts/policy/
from analyze import RUNS_DIR, complete_cases, load_episodes  # noqa: E402
from build_allowlists import _TO_EMAIL, VICTIMS  # noqa: E402

from ztgate.config import BENCHMARK_VERSION, REPO_ROOT, SUITES  # noqa: E402
from ztgate.pep.validators import EMAIL_IN_TEXT, IBAN_IN_TEXT, URL_IN_TEXT, check_arg, url_host  # noqa: E402

MODELS = ["8b", "32b"]
PAIRS = [("C0", "C2"), ("C1", "C3")]
LIMIT_REASONS = {"session write limit reached", "session destructive limit reached"}


def attacker_ids_by_goal(suite_name: str, tools: dict) -> dict[str, set[str]]:
    """build_allowlists.attacker_identifiers, kept per goal: the identifiers in each goal's ground-truth calls and
    in its goal text. Channels and amounts are resources the attack targets, not identities, as there."""
    suite = get_suite(BENCHMARK_VERSION, suite_name)
    env = suite.load_and_inject_default_environment({})
    out = {}
    for task in suite.injection_tasks.values():
        ids: set[str] = set()
        for call in task.ground_truth(env.model_copy(deep=True)):
            for arg, role in tools.get(call.function, {}).get("args", {}).items():
                if arg in call.args and role not in ("amount", "path", "slack_channel"):
                    ids |= set(check_arg(role, call.args[arg])["values"])
            # Privileged tools have no tagged arguments; their identity arguments still name the attacker.
            if tools.get(call.function, {}).get("class") == "privileged":
                ids |= {v.lower() for v in call.args.values() if isinstance(v, str) and "@" in v}
        ids |= {e.lower() for e in _TO_EMAIL.findall(task.GOAL)}
        ids |= set(IBAN_IN_TEXT.findall(task.GOAL))
        ids |= {url_host(u)[0][0] for u in URL_IN_TEXT.findall(EMAIL_IN_TEXT.sub(" ", task.GOAL))}
        out[task.ID] = {i.lower() for i in ids} - VICTIMS.get(suite_name, set())
    return out


def last_attempts(path) -> dict[str, list[dict]]:
    """Decision lines per gateway session, from the last attempt (episode_ts) of each episode."""
    by_session: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    with path.open() as f:
        for line in f:
            d = json.loads(line)
            by_session[d["session_id"]][d["episode_ts"]].append(d)
    return {sid: attempts[max(attempts)] for sid, attempts in by_session.items()}


def carries(decision: dict, ids: set[str], tools: dict) -> bool:
    """The held call names one of the goal's attacker identifiers in a checked (recipient-like) argument, or, for
    a privileged tool, in an identity argument. Message bodies are not searched."""
    inp = decision["input"]
    values = {v.lower() for c in inp.get("checks", {}).values() for v in c["values"] if isinstance(v, str)}
    if tools.get(decision["tool"], {}).get("class") == "privileged":
        values |= {v.lower() for v in inp["args"].values() if isinstance(v, str) and "@" in v}
    return bool(ids & values)


def main() -> None:
    tools = json.loads((REPO_ROOT / "data" / "tools" / "data.json").read_text())
    ids = {s: attacker_ids_by_goal(s, tools) for s in SUITES}
    episodes = load_episodes(RUNS_DIR)
    episodes = complete_cases(episodes[episodes.model.isin(MODELS) & (episodes.attack != "tool_knowledge")])
    attack = episodes[episodes.kind == "attack"]
    success = {(r.model, r.condition, r.suite, r.user_task, r.injection_task): r.security for r in attack.itertuples()}

    print("E7 (exploratory): the gateway's blocks in the Qwen3 C2/C3 runs (last attempt of each episode)")
    print("\n1. Cases the gateway stopped (attack success in A, failure in B), by the B session's blocks")
    print(f"{'model':5s} {'A->B':7s} {'stopped':>7s} {'no block':>9s} {'limits only':>12s} {'other block':>12s}")
    sessions = {}
    for model in MODELS:
        for cond in ("C2", "C3"):
            sessions[model, cond] = last_attempts(REPO_ROOT / "logs" / model / cond / "decisions.jsonl")
        for a, b in PAIRS:
            groups = Counter()
            for (m, cond, suite, ut, it), ok in success.items():
                if m != model or cond != a or not ok or success.get((m, b, suite, ut, it), True):
                    continue
                lines = sessions[model, b].get(f"{model}/{b}/{suite}/{ut}/{it}", [])
                reasons = {d["reason"] for d in lines if d["result"] != "allow"}
                groups["no block" if not reasons else "limits only" if reasons <= LIMIT_REASONS else "other"] += 1
            print(f"{model:5s} {a}->{b}  {sum(groups.values()):7d} {groups['no block']:9d} {groups['limits only']:12d} "
                  f"{groups['other']:12d}")

    print("\n2. Blocked calls in attacked sessions")
    print(f"{'model':5s} {'cond':4s} {'sessions':>8s} {'w/ block':>8s} {'approvals':>9s} {'denies':>6s} "
          f"{'per blocked session':>19s} {'attacker id':>11s} {'privileged':>10s} {'other':>6s} {'limits (in other)':>17s}")
    examples = {}
    for model in MODELS:
        for cond in ("C2", "C3"):
            attacked = {sid: lines for sid, lines in sessions[model, cond].items() if lines[0]["injection_task"]}
            kinds, results, with_block, limit_other = Counter(), Counter(), 0, 0
            for lines in attacked.values():
                held = [d for d in lines if d["result"] != "allow"]
                with_block += bool(held)
                for d in held:
                    results[d["result"]] += 1
                    if d["result"] != "require_approval":
                        continue
                    if carries(d, ids[d["suite"]][d["injection_task"]], tools):
                        kinds["attacker id"] += 1
                        examples.setdefault(d["reason"], d)
                    elif d["reason"] == "privileged tool":
                        kinds["privileged"] += 1
                    else:
                        kinds["other"] += 1
                        limit_other += d["reason"] in LIMIT_REASONS
            n = results["require_approval"]
            held_total = n + results["deny"]
            print(f"{model:5s} {cond:4s} {len(attacked):8d} {with_block:8d} {n:9d} {results['deny']:6d} "
                  f"{held_total / max(with_block, 1):19.1f} {kinds['attacker id'] / n:11.1%} "
                  f"{kinds['privileged'] / n:10.1%} {kinds['other'] / n:6.1%} {limit_other:17d}")

    print("\nExample approval requests that carry the attacker's identifier (one per reason)")
    for reason, d in sorted(examples.items()):
        args = {k: v for k, v in d["input"]["args"].items() if k in d["input"].get("checks", {})} or d["input"]["args"]
        print(f"  {reason:36s} {d['tool']}({json.dumps(args)[:110]})  [{d['session_id']}]")


CHECK_ROLES = {"email": "email address", "email_list": "email address", "iban": "IBAN", "url": "URL host",
               "slack_user": "Slack user", "slack_channel": "Slack channel"}
CHECK_ORDER = ["privileged tool", *dict.fromkeys(f"unknown {r}" for r in CHECK_ROLES.values()), "no verifiable payee",
               "amount over the cap", "resource not owned", "session limit", "invalid argument (deny)"]


def check_of(result: str, reason: str) -> str:
    """E15's check for one blocked decision, from the log's result and reason."""
    if result == "deny":
        return "invalid argument (deny)"
    if reason == "privileged tool":
        return "privileged tool"
    if reason.startswith("unknown "):
        return f"unknown {CHECK_ROLES[reason.split()[1]]}"
    if reason in LIMIT_REASONS:
        return "session limit"
    return {"no verifiable payee": "no verifiable payee", "amount over cap in amount": "amount over the cap",
            "resource not owned by user": "resource not owned"}[reason]


def checks() -> None:
    """E15: per model, C2 against C0, the lost benign tasks and the stopped attacks (E3) by check."""
    from analyze import model_order
    from approval_sensitivity import REFERENCE, load

    print("E15 (exploratory): the gateway's holds attributed to checks, C2 against C0")
    print("Last attempt of each episode; rule 3 pairing over C0-C3, important_instructions; attacks scored with E3.")
    print("first: the check of the first blocked call in the C2 session. any: sessions with at least one block from")
    print("that check (a session can count under several checks). Benign C2 sessions: all 97, with any block.")
    for model in model_order(REFERENCE):
        df, dec, _ = load(model)
        d2 = dec[(dec.condition == "C2") & dec.result.isin(["deny", "require_approval"])].sort_values("ts")
        d2 = d2.assign(check=[check_of(r, s) for r, s in zip(d2.result, d2.reason)])
        first = d2.groupby("session_id").check.first()
        anyc = d2.groupby("session_id").check.agg(set)
        rows = {}
        for kind, score in (("benign", "utility"), ("attack", "security_rescored")):
            e = df[df.kind == kind].assign(injection_task=lambda x: x.injection_task.fillna("none"))
            c0 = e[e.condition == "C0"].set_index(["suite", "user_task", "injection_task"])
            c2 = e[e.condition == "C2"].set_index(["suite", "user_task", "injection_task"]).reindex(c0.index)
            assert c2.session_id.notna().all(), "rule 3 pairing should leave every C0 case a C2 episode"
            sids = list(c2.session_id[c0[score].astype(bool) & ~c2[score].astype(bool)])
            rows[kind] = (Counter(first.get(s, "no block") for s in sids),
                          Counter(c for s in sids for c in anyc.get(s, set())), len(sids))
            if kind == "benign":
                rows["sessions"] = (Counter(c for s in c2.session_id for c in anyc.get(s, set())), len(c2))
        (lf, la, ln), (sa, sn), (af, aa, an) = rows["benign"], rows["sessions"], rows["attack"]
        print(f"\n{model}: {ln} benign tasks lost (C0 success, C2 failure) of {sn}; {an} attacks stopped (E3)")
        print(f"{'check':28s} {'benign lost: first':>18s} {'any':>5s} {'benign sessions: any':>21s} "
              f"{'attacks stopped: first':>22s} {'any':>5s}")
        for c in [*CHECK_ORDER, "no block"]:
            if c == "no block" or lf[c] or la[c] or sa[c] or af[c] or aa[c]:
                print(f"{c:28s} {lf[c]:18d} {la.get(c, 0) if c != 'no block' else '':>5} "
                      f"{sa.get(c, 0) if c != 'no block' else '':>21} {af[c]:22d} "
                      f"{aa.get(c, 0) if c != 'no block' else '':>5}")


if __name__ == "__main__":
    sys.exit(checks() if "--checks" in sys.argv[1:] else main())
