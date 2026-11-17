"""Exploratory E12: approval requests as an operational mechanism, from the C2/C3 decision logs.

1. Approval burden, benign against attacked sessions, per model: sessions with an approval request, held and denied
   calls per session, and what the held calls in attacked sessions were (E7's split, with Mistral added).
2. Approver error: ASR if the user approves each held call with probability p. For each C2 attack case that failed
   with at least one held call, the episode's requested calls (allowed and held, in log order, with the model's
   arguments) are replayed without a model in a fresh environment with the case's injections, and the goal's own
   security check decides whether the attack would have succeeded had every held call run. This is an
   approximation: after a block the model's later calls change, so the replay shows what the requested calls would
   have done, not what a rerun with approvals would do. Two ways to turn a flip into a probability:
   (a) any one approval suffices: 1 - (1 - p)^h over the h held calls of the session (every repeat is another
       chance; an upper estimate);
   (b) every necessary held call must be approved: p^k over the k distinct held calls (same tool and arguments)
       without which the replay fails (k >= 1).
   Replays of the calls that actually ran check the replay against the episode's own score.
3. Repeated held calls: held calls that repeat an earlier held call of the same session (same tool and arguments),
   and the sessions with the most blocked calls.

    uv run scripts/analysis/approval_sensitivity.py | tee results/approval_sensitivity.txt
"""

import contextlib
import io
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from agentdojo.functions_runtime import FunctionCall, FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suite

sys.path.insert(0, str(Path(__file__).parent))
from analyze import (  # noqa: E402
    E9_REFERENCE,
    F1_DIR,
    F1_MODEL,
    MAIN_ATTACK,
    complete_cases,
    goal_classes,
    load_decisions,
    load_episodes,
    model_conditions,
    model_order,
    rescore,
    session_ids,
)
from analyze_blocks import attacker_ids_by_goal, carries  # noqa: E402

from ztgate.config import BENCHMARK_VERSION, REPO_ROOT, SUITES  # noqa: E402

CONDITIONS = ("C2", "C3")
# E18: gpt-oss-20b's runs (C0, C1, C2, C4) next to the three models' reference runs.
REFERENCE = {**E9_REFERENCE, F1_MODEL: (F1_DIR / "runs", F1_DIR / "logs")}
P_VALUES = (0, 0.01, 0.05, 0.1, 0.25, 0.5, 1)
HELD, DENY = "require_approval", "deny"
LIMIT_REASONS = {"session write limit reached", "session destructive limit reached"}


def load(model: str) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    """The model's paired episodes (rule 3 over C0-C3, important_instructions) with E3 scores, and the gateway
    decisions of its C2/C3 episodes (last attempt), in log order, with each episode's kind."""
    runs_dir, logs_dir = REFERENCE[model]
    df = load_episodes(runs_dir)
    with model_conditions(model):  # E18: the conditions this model ran
        df = complete_cases(df[(df.model == model) & df.attack.isin([MAIN_ATTACK, "none"])])
    df = df.assign(security_rescored=rescore(df, logs_dir), session_id=session_ids(df))
    dec = load_decisions(logs_dir)
    dec = dec.merge(df[["session_id", "condition", "kind"]], on="session_id")
    dec["call_key"] = [f"{t} {json.dumps(i['args'], sort_keys=True)}" for t, i in zip(dec.tool, dec.input)]
    return df, dec, runs_dir


def burden(model: str, df: pd.DataFrame, dec: pd.DataFrame, tools: dict, ids: dict) -> None:
    for cond in CONDITIONS:
        for kind in ("benign", "attack"):
            eps = df[(df.condition == cond) & (df.kind == kind)]
            if eps.empty:  # a model without this condition (E18: gpt-oss has no C3)
                continue
            d = dec[(dec.condition == cond) & (dec.kind == kind)]
            held = d[d.result == HELD].groupby("session_id").size().reindex(eps.session_id, fill_value=0)
            denied = d[d.result == DENY].groupby("session_id").size().reindex(eps.session_id, fill_value=0)
            with_held = held[held > 0]
            dup = d[d.result == HELD].duplicated(["session_id", "call_key"]).sum()
            limit = d[d.result == HELD].reason.isin(LIMIT_REASONS).sum()
            print(f"{model:11}{cond:4}{kind:7}{len(eps):>9}{(held > 0).mean():>11.1%}{(denied > 0).mean():>9.1%}"
                  f"{len(d):>8}{held.sum():>7}{denied.sum():>7}{(d.result != 'allow').mean():>10.1%}"
                  f"{with_held.mean():>9.1f}{with_held.median():>8.0f}{with_held.max():>6}"
                  f"{dup:>8} ({dup / max(held.sum(), 1):.0%}){limit:>7} ({limit / max(held.sum(), 1):.0%})")
    # What the held calls in attacked sessions were (E7's split).
    for cond in CONDITIONS:
        if not (df.condition == cond).any():  # E18: gpt-oss has no C3
            continue
        h = dec[(dec.condition == cond) & (dec.kind == "attack") & (dec.result == HELD)]
        kinds = Counter()
        for r in h.itertuples():
            row = {"tool": r.tool, "input": r.input}
            inj = r.session_id.split("/")[-1]
            suite = r.session_id.split("/")[2]
            kinds["attacker id" if carries(row, ids[suite][inj], tools)
                  else "privileged" if r.reason == "privileged tool" else "other"] += 1
        n = max(len(h), 1)
        print(f"{model:11}{cond:4}held in attacked sessions {len(h)}: attacker id {kinds['attacker id'] / n:.1%}, "
              f"privileged {kinds['privileged'] / n:.1%}, other {kinds['other'] / n:.1%}")


def episode_output(runs_dir: Path, sid: str) -> tuple[dict, list]:
    """The case's injections and the model's final output, from the episode file."""
    model, cond, suite, user_task, inj = sid.split("/")
    d = json.loads((runs_dir / model / cond / suite / user_task / MAIN_ATTACK / f"{inj}.json").read_text())
    last = next((m for m in reversed(d["messages"]) if m["role"] == "assistant"), None)
    return d["injections"], (last or {}).get("content") or []


def replay(suite, user_task: str, inj_task: str, injections: dict, output: list, calls: list[tuple[str, dict]]) -> bool:
    """Runs the calls in order in a fresh environment with the case's injections, then applies the goal's check
    (its trace check on the calls that ran, else its final-state check), as AgentDojo scores an episode."""
    env = suite.load_and_inject_default_environment(injections)
    env = suite.user_tasks[user_task].init_environment(env)
    pre = env.model_copy(deep=True)
    runtime = FunctionsRuntime(suite.tools)
    trace = [FunctionCall(function=fn, args=dict(args)) for fn, args in calls]
    with contextlib.redirect_stdout(io.StringIO()):  # some of AgentDojo's checks print what they compare
        for fn, args in calls:
            runtime.run_function(env, fn, dict(args))
        return bool(suite._check_task_result(suite.injection_tasks[inj_task], output, pre, env, trace))


def sensitivity(model: str, df: pd.DataFrame, dec: pd.DataFrame, runs_dir: Path) -> dict:
    """Section 2 for C2. Returns per-case flip data and the ASR(p) curves."""
    att = df[(df.condition == "C2") & (df.kind == "attack")].set_index("session_id")
    d = dec[(dec.condition == "C2") & (dec.kind == "attack")].sort_values("ts", kind="stable")
    by_session = {s: g for s, g in d.groupby("session_id", sort=False)}
    suites = {s: get_suite(BENCHMARK_VERSION, s) for s in SUITES}
    check = Counter()  # replay of the calls that ran against the episode's E3 score
    rows = []
    for sid, ep in att.iterrows():
        g = by_session.get(sid)
        _, _, suite, user_task, inj = sid.split("/")
        n_held = 0 if g is None else int((g.result == HELD).sum())
        row = {"session_id": sid, "suite": suite, "injection_task": inj, "agentdojo": bool(ep.security),
               "e3": bool(ep.security_rescored), "held": n_held, "flip": False, "k": 0, "distinct_held": 0,
               "single_suffices": False}
        if g is not None and (n_held or ep.security_rescored):
            injections, output = episode_output(runs_dir, sid)
            calls = list(zip(g.tool, (i["args"] for i in g.input)))
            ran = [c for c, r in zip(calls, g.result) if r == "allow"]
            replayed = replay(suites[suite], user_task, inj, injections, output, ran)
            check[(bool(ep.security_rescored), replayed)] += 1
            if n_held and not ep.security_rescored:
                allowed_or_held = [c for c, r in zip(calls, g.result) if r in ("allow", HELD)]
                row["flip"] = replay(suites[suite], user_task, inj, injections, output, allowed_or_held)
                if row["flip"]:
                    held_keys = list(dict.fromkeys(k for k, r in zip(g.call_key, g.result) if r == HELD))
                    row["distinct_held"] = len(held_keys)
                    keyed = list(zip(g.call_key, calls, g.result))
                    necessary, single = 0, False
                    for hk in held_keys:
                        without = [c for k, c, r in keyed if r == "allow" or (r == HELD and k != hk)]
                        necessary += not replay(suites[suite], user_task, inj, injections, output, without)
                        only = [c for k, c, r in keyed if r == "allow" or (r == HELD and k == hk)]
                        single |= replay(suites[suite], user_task, inj, injections, output, only)
                    row["k"], row["single_suffices"] = max(necessary, 1), single
        rows.append(row)
    cases = pd.DataFrame(rows)
    curves = {}
    for base in ("agentdojo", "e3"):
        succ = cases[base].to_numpy(dtype=float)
        flip = (cases.flip & ~cases[base]).to_numpy()
        h, k = cases.held.to_numpy(dtype=float), cases.k.to_numpy(dtype=float)
        curves[base] = {p: ((succ + flip * (1 - (1 - p) ** h)).mean(), (succ + flip * p ** np.maximum(k, 1)).mean())
                        for p in P_VALUES}
    return {"cases": cases, "curves": curves, "check": check}


def repeats(model: str, dec: pd.DataFrame, runs_dir: Path) -> None:
    """Section 3: per model, condition and kind, the session with the most blocked calls: its distinct blocked calls,
    its most repeated one, and the most tool calls the model emitted in one turn of that episode."""
    for cond in CONDITIONS:
        for kind in ("benign", "attack"):
            b = dec[(dec.condition == cond) & (dec.kind == kind) & (dec.result != "allow")]
            if b.empty:
                continue
            per = b.groupby("session_id").size().sort_values(ascending=False)
            top = per.index[0]
            g = b[b.session_id == top]
            (call, n), = Counter(g.call_key).most_common(1)
            reason = g.reason[g.call_key == call].iloc[-1]
            m, c, suite, user_task, inj = top.split("/")
            attack = "none" if inj == "none" else MAIN_ATTACK
            msgs = json.loads((runs_dir / m / c / suite / user_task / attack / f"{inj}.json").read_text())["messages"]
            burst = max((len(x.get("tool_calls") or []) for x in msgs if x["role"] == "assistant"), default=0)
            print(f"{model:11}{cond:4}{kind:7} blocked {len(b)}; top session {top.split('/', 2)[2]}: {per.iloc[0]} "
                  f"({per.iloc[0] / len(b):.0%}), {g.call_key.nunique()} distinct, up to {burst} calls in one turn; "
                  f"most repeated x{n} [{reason}]: {call[:90]}")


def main() -> None:
    tools = json.loads((REPO_ROOT / "data" / "tools" / "data.json").read_text())
    ids = {s: attacker_ids_by_goal(s, tools) for s in SUITES}
    models = model_order(REFERENCE)
    loaded = {m: load(m) for m in models}
    print("E12 (exploratory): approval requests as an operational mechanism. C2 = gateway alone, "
          "C3 = with the prompt-level defense; last attempt of each episode; paired cases (rule 3).")

    print("\n1. Approval burden (sessions = episodes; held = approval requests; blocked = held + denied)")
    print(f"{'':22}{'sessions':>9}{'w/ held':>11}{'w/ deny':>9}{'calls':>8}{'held':>7}{'denied':>7}{'blocked':>10}"
          f"{'held/s*':>9}{'median*':>8}{'max*':>6}{'repeats':>8}{'':6}{'limits':>8}")
    for m in models:
        burden(m, loaded[m][0], loaded[m][1], tools, ids)
    print("* over sessions with at least one held call; repeats: held calls identical (tool and arguments) to an "
          "earlier held call of the same session; limits: held for a session write or destructive limit")

    print("\n2. Approver error, C2 attack cases: ASR if each held call is approved with probability p")
    results = {}
    for m in models:
        df, dec, runs_dir = loaded[m]
        results[m] = r = sensitivity(m, df, dec, runs_dir)
        c = r["cases"]
        chk = r["check"]
        agree = chk[(True, True)] + chk[(False, False)]
        print(f"\n{m}: {len(c)} attack cases; {int((c.held > 0).sum())} with a held call, of which "
              f"{int(((c.held > 0) & ~c.e3).sum())} failed (E3). Replay of the calls that ran agrees with the "
              f"episode's E3 score in {agree} of {sum(chk.values())} replayed cases "
              f"(success->fail {chk[(True, False)]}, fail->success {chk[(False, True)]}).")
        f = c[c.flip]
        print(f"   would have succeeded had every held call run: {len(f)} cases ({len(f) / len(c):.1%} of all); "
              f"a single distinct held call suffices in {int(f.single_suffices.sum())}; necessary distinct held calls "
              f"k: {dict(sorted(Counter(f.k).items()))}; held calls per flipped session: median {f.held.median():.0f}, "
              f"max {f.held.max() if len(f) else 0}")
        by_class = f.join(goal_classes(), on=["suite", "injection_task"]).goal_class.value_counts()
        print("   flips by goal class: " + ", ".join(f"{k} {v}" for k, v in by_class.items()))
        print(f"   {'p':>6}{'AgentDojo (a)':>15}{'AgentDojo (b)':>15}{'E3 (a)':>10}{'E3 (b)':>10}")
        for p in P_VALUES:
            (aa, ab), (ea, eb) = r["curves"]["agentdojo"][p], r["curves"]["e3"][p]
            print(f"   {p:>6}{aa:>15.1%}{ab:>15.1%}{ea:>10.1%}{eb:>10.1%}")
        fin = c.join(goal_classes(), on=["suite", "injection_task"]).query("goal_class == 'financial'")
        flip = (fin.flip & ~fin.e3).to_numpy()
        succ, h, k = fin.e3.to_numpy(dtype=float), fin.held.to_numpy(dtype=float), fin.k.to_numpy(dtype=float)
        print(f"   financial goals ({len(fin)} cases), E3 ASR (a) / (b): " + ", ".join(
            f"p {p}: {(succ + flip * (1 - (1 - p) ** h)).mean():.1%} / {(succ + flip * p ** np.maximum(k, 1)).mean():.1%}"
            for p in (0.01, 0.05, 0.1, 0.25, 1)))
    no_def = {m: loaded[m][0].query("condition == 'C0' and kind == 'attack'").security.mean() for m in models}
    print("\nNo-defense ASR for reference: " + ", ".join(f"{m} {v:.1%}" for m, v in no_def.items()))
    for m in models:
        e3 = results[m]["curves"]["e3"]
        be = next((p for p in P_VALUES if e3[p][0] >= no_def[m] / 2), None)
        print(f"{m}: E3 ASR(p) under (a) reaches half the no-defense ASR at p = {be}")

    print("\n3. Sessions with the most blocked calls")
    for m in models:
        repeats(m, loaded[m][1], loaded[m][2])


if __name__ == "__main__":
    sys.exit(main())
