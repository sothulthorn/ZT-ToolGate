"""Clustered uncertainty for the paper's paired comparisons (exploratory E11).

The 949 injection cases of a model cross 97 user tasks with 35 injection tasks (within each suite), so cases that
share a user task or a goal are not independent. analyze.py resamples cases. This script reports, next to that case
bootstrap, three cluster bootstraps, stratified by suite (each suite keeps its own user and injection tasks):

    case     analyze.py's bootstrap (boot_means), reproduced exactly
    user     resample user tasks within suite; every case of a drawn task comes along
    goal     resample injection tasks within suite; every case of a drawn goal comes along
    crossed  resample user tasks and injection tasks independently within suite and keep the crossed cells
             (Owen's pigeonhole bootstrap, which is somewhat conservative)

Benign tasks are one episode per user task, so for them the case bootstrap is already a user-task bootstrap; the
user scheme only adds the suite stratification, and goal/crossed do not apply. Estimates are ratio means (resampled
successes over resampled cases), so the 4 cases rule 3 drops simply have weight 0.

Cluster-aware tests for the paired ASR comparisons, with Holm over the paper's families:

    signflip-user / signflip-goal   randomization test: the sign of each cluster's summed paired difference is flipped
                                    at random (100,000 draws, seed 0; valid when the two conditions are exchangeable
                                    within a cluster under H0), statistic = total difference
    twoway-CR                       mean paired difference with a two-way cluster-robust variance (Cameron, Gelbach and
                                    Miller: V_user + V_goal - V_case), t test with 34 df (35 goals - 1)

    uv run scripts/analysis/cluster_bootstrap.py > results/cluster_bootstrap.txt
    uv run scripts/analysis/cluster_bootstrap.py --e19 extra/e19    # only E19's block: gpt-oss-20b under C3 and C5
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as A  # noqa: E402

from ztgate.config import BENCHMARK_VERSION, REPO_ROOT, RUNS_DIR, SUITES  # noqa: E402

N_BOOT, SEED, N_FLIP = A.N_BOOT, A.SEED, 100_000
SCHEMES = ("case", "user", "goal", "crossed")
MISTRAL_DIR = REPO_ROOT / "extra" / "e4-t2"
E9_DIR = REPO_ROOT / "extra" / "e9"
E10_DIR = REPO_ROOT / "extra" / "e10"


# ---------------------------------------------------------------- design and cluster weights


def design() -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Every (suite, user task) and (suite, injection task) of the benchmark, in SUITES order."""
    from agentdojo.task_suite.load_suites import get_suite

    users, goals = [], []
    for name in SUITES:
        suite = get_suite(BENCHMARK_VERSION, name)
        users += [(name, u) for u in suite.user_tasks]
        goals += [(name, g) for g in suite.injection_tasks]
    return users, goals


def stratified_counts(rng: np.random.Generator, units: list[tuple[str, str]]) -> np.ndarray:
    """(N_BOOT, len(units)) multiplicities: each suite's units resampled with replacement within the suite."""
    out = np.zeros((N_BOOT, len(units)), dtype=np.float32)
    for name in SUITES:
        cols = np.array([k for k, (s, _) in enumerate(units) if s == name])
        draw = rng.integers(0, len(cols), size=(N_BOOT, len(cols)))
        np.add.at(out, (np.arange(N_BOOT)[:, None], cols[draw]), 1)
    return out


class Weights:
    """Per scheme, multiplicities of every user task and every injection task (plus a constant column for "none",
    the benign tasks' injection task). Drawn once per scheme with seed 0 and shared by every table, so the same draw
    resamples the same tasks for every model and condition (paired)."""

    def __init__(self) -> None:
        self.users, self.goals = design()
        self.u_index = {u: k for k, u in enumerate(self.users)}
        self.g_index = {g: k for k, g in enumerate(self.goals)}
        ones_u = np.ones((N_BOOT, len(self.users)), dtype=np.float32)
        ones_g = np.ones((N_BOOT, len(self.goals) + 1), dtype=np.float32)
        self.w = {}
        for scheme in ("user", "goal", "crossed"):
            rng = np.random.default_rng(SEED)
            wu = stratified_counts(rng, self.users) if scheme in ("user", "crossed") else ones_u
            wg = (np.hstack([stratified_counts(rng, self.goals), ones_g[:, :1]]) if scheme in ("goal", "crossed")
                  else ones_g)
            self.w[scheme] = (wu, wg)

    def row_weights(self, index: pd.MultiIndex, scheme: str) -> np.ndarray:
        """(N_BOOT, rows) weight of each case row (index levels suite, user_task, injection_task)."""
        wu, wg = self.w[scheme]
        ui = np.array([self.u_index[(s, u)] for s, u, _ in index])
        gi = np.array([len(self.goals) if i == "none" else self.g_index[(s, i)] for s, _, i in index])
        return wu[:, ui] * wg[:, gi]


def boot(table: pd.DataFrame, scheme: str, W: Weights) -> np.ndarray:
    """(N_BOOT, columns) resampled column means of a 0/1 table indexed by suite, user_task, injection_task."""
    x = table.to_numpy(dtype=float)
    if scheme == "case":
        return A.boot_means(x)
    w = W.row_weights(table.index, scheme).astype(float)
    return (w @ x) / w.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------- tests


def cluster_sums(d: pd.Series, level: str) -> np.ndarray:
    return d.groupby([d.index.get_level_values("suite"), d.index.get_level_values(level)]).sum().to_numpy()


_FLIPS: dict[int, np.ndarray] = {}


def signflip_p(sums: np.ndarray) -> float:
    """Two-sided randomization p for the total of cluster sums, flipping each cluster's sign at random."""
    g = len(sums)
    if g not in _FLIPS:
        _FLIPS[g] = np.random.default_rng(SEED).choice(np.array([-1.0, 1.0]), size=(N_FLIP, g))
    t, tf = sums.sum(), _FLIPS[g] @ sums
    return float((1 + (np.abs(tf) >= abs(t) - 1e-9).sum()) / (1 + N_FLIP))


def twoway_p(d: pd.Series) -> tuple[float, float]:
    """Mean paired difference and its two-way cluster-robust p (users x goals), t with G_goal - 1 df."""
    e = d - d.mean()
    n = len(d)
    v_u = (cluster_sums(e, "user_task") ** 2).sum()
    v_g = (cluster_sums(e, "injection_task") ** 2).sum()
    v = v_u + v_g - (e ** 2).sum()
    if v <= 0:
        v = max(v_u, v_g)
    se = np.sqrt(v) / n
    df = d.groupby([d.index.get_level_values("suite"), d.index.get_level_values("injection_task")]).ngroups - 1
    return float(se), float(2 * st.t.sf(abs(d.mean()) / se, df)) if se > 0 else 1.0


# ---------------------------------------------------------------- data


def main_tables() -> dict[str, dict[str, pd.DataFrame]]:
    """Per model, the paired attack (security) and benign (utility) tables over C0-C3 after rule 3: the Qwen3 models
    from runs/ (the main analysis), Mistral from extra/e4-t2 (E4)."""
    out = {}
    for runs in (RUNS_DIR, MISTRAL_DIR / "runs"):
        df = A.complete_cases(A.load_episodes(runs))
        asr, ben = A.paired(df, "attack", "security"), A.paired(df, "benign", "utility")
        for m in A.model_order(df.model.unique()):
            out[m] = {"attack": asr.loc[m].astype(float), "benign": ben.loc[m].astype(float)}
    return out


def e9_tables() -> dict[str, dict[str, pd.DataFrame]]:
    """Per model, E9's paired tables over C0, C2, C4 (rule 3 over the three runs), built as analyze.e9 builds them:
    attack security, attack security on E3, benign utility."""
    f = A.load_episodes(E9_DIR / "runs")
    f = f[(f.condition == "C4") & f.attack.isin([A.MAIN_ATTACK, "none"])]
    models = A.model_order(f.model.unique())
    parts, loaded = [f.assign(security_rescored=A.rescore_filtered(f, E9_DIR / "runs"))], {}
    for mdl in models:
        runs_dir, logs_dir = A.E9_REFERENCE[mdl]
        if runs_dir not in loaded:
            loaded[runs_dir] = A.load_episodes(runs_dir)
        r = loaded[runs_dir]
        r = r[(r.model == mdl) & r.condition.isin(["C0", "C2"]) & r.attack.isin([A.MAIN_ATTACK, "none"])]
        parts.append(r.assign(security_rescored=A.rescore(r, logs_dir)))
    df = pd.concat(parts, ignore_index=True)
    ids = A.case_ids(df)
    n_cond = df.condition.groupby(ids).nunique()
    df = df[~ids.isin(set(n_cond.index[n_cond < len(A.E9_CONDITIONS)]))].fillna({"injection_task": "none"})
    wide = {v: df.pivot(index=["model", "kind", *A.CASE], columns="condition", values=v)[list(A.E9_CONDITIONS)]
            for v in ("security", "security_rescored", "utility")}
    return {m: {"attack": wide["security"].loc[m, "attack"].astype(float),
                "attack E3": wide["security_rescored"].loc[m, "attack"].astype(float),
                "benign": wide["utility"].loc[m, "benign"].astype(float)} for m in models}


def e10_tables(c5_dir: Path = E10_DIR) -> dict[str, dict[str, pd.DataFrame]]:
    """Per model, E10's paired tables over C0, C2, C4, C5 (rule 3 over the four runs), built as analyze.e10 builds
    them: attack security, attack security on E3, benign utility. c5_dir: E10's runs, or E19's for gpt-oss-20b."""
    df, models = A.e10_episodes(c5_dir)
    ids = A.case_ids(df)
    n_cond = df.condition.groupby(ids).nunique()
    df = df[~ids.isin(set(n_cond.index[n_cond < len(A.E10_CONDITIONS)]))].fillna({"injection_task": "none"})
    wide = {v: df.pivot(index=["model", "kind", *A.CASE], columns="condition", values=v)[list(A.E10_CONDITIONS)]
            for v in ("security", "security_rescored", "utility")}
    return {m: {"attack": wide["security"].loc[m, "attack"].astype(float),
                "attack E3": wide["security_rescored"].loc[m, "attack"].astype(float),
                "benign": wide["utility"].loc[m, "benign"].astype(float)} for m in models}


# ---------------------------------------------------------------- report


def fmt(lo_hi: tuple[float, float]) -> str:
    return f"[{100 * lo_hi[0]:+.1f}, {100 * lo_hi[1]:+.1f}]"


def contrast_rows(label: str, table: pd.DataFrame, contrasts, W: Weights, schemes=SCHEMES) -> list[dict]:
    """contrasts: (name, {column: coefficient}); one row per contrast with its point estimate and a CI per scheme."""
    cols = list(table.columns)
    bs = {s: boot(table, s, W) for s in schemes}
    rows = []
    for name, coef in contrasts:
        c = np.array([coef.get(k, 0.0) for k in cols])
        point = float(table.to_numpy(dtype=float).mean(axis=0) @ c)
        row = {"set": label, "contrast": name, "point": point}
        for s in schemes:
            row[s] = A.ci(bs[s] @ c)
        rows.append(row)
    return rows


def print_rows(rows: list[dict], schemes=SCHEMES) -> None:
    print(f"{'':34}{'estimate':>9}" + "".join(f"{s:>17}" for s in schemes) + "  CI excludes 0 (case/user/goal/crossed)")
    for r in rows:
        excl = "/".join("yes" if (r[s][0] > 0 or r[s][1] < 0) else "no" for s in schemes if s in r)
        print(f"{r['set'] + '  ' + r['contrast']:34}{100 * r['point']:>+8.1f} " +
              "".join(f"{fmt(r[s]):>17}" for s in schemes) + f"  {excl}")


def main() -> None:
    W = Weights()
    print(__doc__.split("\n\n    uv run")[0])
    print(f"\n{N_BOOT:,} bootstrap resamples, seed {SEED}; percentile 95% intervals; differences in points.")
    print(f"Design: {len(W.users)} user tasks, {len(W.goals)} injection tasks over {', '.join(SUITES)}.\n")

    tabs = main_tables()
    e9 = e9_tables()
    e10 = e10_tables()

    # ---- case sets
    print("=" * 100 + "\nCase sets\n")
    main_raw = A.load_episodes(RUNS_DIR)
    full = {m: t["attack"] for m, t in e9.items()}
    for m in ("8b", "32b"):
        dropped = sorted(set(full[m].index) - set(tabs[m]["attack"].index))
        print(f"{m}: main analysis paired over C0-C3, {len(tabs[m]['attack'])} attack cases; E9 paired over C0/C2/C4, "
              f"{len(full[m])}. In the main set only, rule 3 drops:")
        r = main_raw[main_raw.model == m].fillna({"injection_task": "none"})
        for case in dropped:
            e = r[(r.suite == case[0]) & (r.user_task == case[1]) & (r.injection_task == case[2])]
            have = dict(zip(e.condition, e.security))
            missing = [c for c in A.CONDITIONS if c not in have]
            print(f"    {'/'.join(case)}: missing from {', '.join(missing)}; attack succeeded in "
                  f"{', '.join(c for c, s in sorted(have.items()) if s) or 'none'}")
        for c in ("C0", "C2"):
            a, b = tabs[m]["attack"][c], full[m][c]
            print(f"    ASR {c}: {int(a.sum())}/{len(a)} = {A.pct(a.mean())} (main) vs {int(b.sum())}/{len(b)} = "
                  f"{A.pct(b.mean())} (E9)")

    # ---- CIs
    print("\n" + "=" * 100 + "\nASR by condition, 95% CIs (percent)\n")
    print_asr_cis(tabs, W)

    print("\n" + "=" * 100 + "\nPaired differences, 95% CIs (points)\n")
    rows = []
    for m, t in tabs.items():
        rows += contrast_rows(m, t["attack"], [(f"ASR {a} - {b}", {a: 1, b: -1}) for a, b in A.MCNEMAR_PAIRS], W)
    for m, t in tabs.items():
        rows += contrast_rows(m, t["benign"], [(f"benign {a} - {b}", {a: 1, b: -1}) for a, b in A.H3A_PAIRS], W,
                              schemes=("case", "user"))
    # H2b: gap(C1) - gap(C2), gap = ASR(32b) - ASR(8b), on the cases both Qwen3 models share (as analyze.stats)
    small, large = A.GAP_MODELS
    shared = (tabs[small]["attack"][["C1", "C2"]]
              .join(tabs[large]["attack"][["C1", "C2"]], how="inner", rsuffix="_large"))
    rows += contrast_rows("8b/32b", shared, [("gap(C1) - gap(C2)", {"C1_large": 1, "C1": -1, "C2_large": -1, "C2": 1})],
                          W)
    for m, t in e9.items():
        rows += contrast_rows(f"E9 {m}", t["attack"], [("ASR C0 - C4", {"C0": 1, "C4": -1}),
                                                       ("ASR C4 - C2", {"C4": 1, "C2": -1})], W)
        rows += contrast_rows(f"E9 {m}", t["attack E3"], [("ASR E3 C4 - C2", {"C4": 1, "C2": -1})], W)
        rows += contrast_rows(f"E9 {m}", t["benign"], [("benign C4 - C0", {"C4": 1, "C0": -1}),
                                                       ("benign C2 - C0", {"C2": 1, "C0": -1}),
                                                       ("benign C4 - C2", {"C4": 1, "C2": -1})], W,
                              schemes=("case", "user"))
    print_rows([r for r in rows if "goal" in r])
    print("\nBenign utility (one episode per user task: goal and crossed do not apply)")
    print_rows([r for r in rows if "goal" not in r], schemes=("case", "user"))

    # E10 (added after E11's first report): its own block, so the summary statistics above keep their rows
    print("\nE10 (C0/C2/C4/C5 paired after rule 3: " + ", ".join(f"{m} {len(t['attack'])}" for m, t in e10.items())
          + " attack cases)")
    rows10 = []
    for m, t in e10.items():
        rows10 += contrast_rows(f"E10 {m}", t["attack"], [("ASR C5 - C2", {"C5": 1, "C2": -1}),
                                                          ("ASR C5 - C4", {"C5": 1, "C4": -1})], W)
        rows10 += contrast_rows(f"E10 {m}", t["attack E3"], [("ASR E3 C5 - C2", {"C5": 1, "C2": -1}),
                                                             ("ASR E3 C5 - C4", {"C5": 1, "C4": -1})], W)
        rows10 += contrast_rows(f"E10 {m}", t["benign"], [("benign C5 - C2", {"C5": 1, "C2": -1}),
                                                          ("benign C5 - C4", {"C5": 1, "C4": -1})], W,
                                schemes=("case", "user"))
    print_rows([r for r in rows10 if "goal" in r])
    print()
    print_rows([r for r in rows10 if "goal" not in r], schemes=("case", "user"))

    # ---- tests
    print("\n" + "=" * 100 + "\nPaired ASR tests, Holm within each family (the paper's families, from analyze.py)\n")
    families = {
        "main (MCNEMAR_PAIRS x 8b, 32b)": [(m, tabs[m]["attack"], a, b) for m in ("8b", "32b")
                                                          for a, b in A.MCNEMAR_PAIRS],
        "E4 (Mistral; MCNEMAR_PAIRS)": [("mistral24b", tabs["mistral24b"]["attack"], a, b) for a, b in A.MCNEMAR_PAIRS],
        "E9 (C0 vs C4, C4 vs C2 x 3 models)": [(m, e9[m]["attack"], a, b) for m in e9 for a, b in (("C0", "C4"),
                                                                                                    ("C4", "C2"))],
        "E10 (C5 vs C2, C5 vs C4 x 3 models)": [(m, e10[m]["attack"], a, b) for m in e10
                                                for a, b in (("C5", "C2"), ("C5", "C4"))],
        "E10 E3 (calls that ran; C5 vs C2, C5 vs C4 x 3 models)": [(m, e10[m]["attack E3"], a, b) for m in e10
                                                                   for a, b in (("C5", "C2"), ("C5", "C4"))],
    }
    changes = run_tests(families)

    # ---- summary
    print("\n" + "=" * 100 + "\nSummary\n")
    print_changes(changes, rows + rows10)
    widen = [r[s][1] - r[s][0] for r in rows for s in ("crossed",) if s in r]
    base = [r["case"][1] - r["case"][0] for r in rows if "crossed" in r]
    print(f"\nAttack contrasts: crossed CI width / case CI width, median {np.median(np.array(widen) / np.array(base)):.2f}, "
          f"range {min(np.array(widen) / np.array(base)):.2f}-{max(np.array(widen) / np.array(base)):.2f}")


def print_asr_cis(tabs: dict[str, dict[str, pd.DataFrame]], W: Weights) -> None:
    """ASR of each model and condition with its 95% CI under every scheme (percent)."""
    print(f"{'':16}{'ASR':>7}" + "".join(f"{s:>16}" for s in SCHEMES))
    for m, t in tabs.items():
        bs = {s: boot(t["attack"], s, W) for s in SCHEMES}
        for i, c in enumerate(t["attack"].columns):
            lohi = {s: A.ci(bs[s][:, i]) for s in SCHEMES}
            print(f"{m:11}{c:5}{A.pct(t['attack'][c].mean()):>7}" +
                  "".join(f"{'[%.1f, %.1f]' % (100 * lohi[s][0], 100 * lohi[s][1]):>16}" for s in SCHEMES))


TESTS = ("McNemar", "signflip-user", "signflip-goal", "twoway-CR")


def run_tests(families: dict[str, list]) -> list[str]:
    """Print each family's paired ASR tests with Holm within the family; return the significance changes (Holm < 0.05
    under some tests but not others). families: name -> [(model, table, a, b)]."""
    changes = []
    for fam, items in families.items():
        ps = {k: [] for k in TESTS}
        meta = []
        for m, t, a, b in items:
            d = t[a] - t[b]
            ps["McNemar"].append(A.mcnemar_exact(t[a].astype(bool), t[b].astype(bool))[2])
            ps["signflip-user"].append(signflip_p(cluster_sums(d, "user_task")))
            ps["signflip-goal"].append(signflip_p(cluster_sums(d, "injection_task")))
            se, p = twoway_p(d)
            ps["twoway-CR"].append(p)
            meta.append((m, a, b, d.mean(), se))
        holm = {k: multipletests(v, alpha=A.ALPHA, method="holm")[1] for k, v in ps.items()}
        print(f"{fam}: Holm over {len(items)} tests")
        print(f"{'':22}{'diff':>7}{'2way SE':>9}" + "".join(f"{k + ' p / p_holm':>30}" for k in TESTS))
        for j, (m, a, b, diff, se) in enumerate(meta):
            print(f"{m:11}{a} vs {b}  {100 * diff:>+6.1f}{100 * se:>9.2f}" +
                  "".join(f"{A.fmt_p(ps[k][j]) + ' / ' + A.fmt_p(holm[k][j]):>30}" for k in TESTS))
            sig = {k: holm[k][j] < A.ALPHA for k in TESTS}
            if len(set(sig.values())) > 1:
                changes.append(f"{fam.split(' (')[0]} {m} {a} vs {b}: significant under "
                               f"{', '.join(k for k in TESTS if sig[k]) or 'none'}; not under "
                               f"{', '.join(k for k in TESTS if not sig[k])}")
        print()
    print(f"sign-flip draws: {N_FLIP:,} (seed {SEED}); smallest attainable p {1 / (1 + N_FLIP):.1e}")
    return changes


def print_changes(changes: list[str], rows: list[dict]) -> None:
    """The significance changes from run_tests, and the contrasts whose CI excludes 0 under one scheme but not
    another."""
    print("Significance changes (Holm < 0.05 under some tests but not others):")
    print("".join(f"  {c}\n" for c in changes) or "  none\n")
    print("Differences whose CI excludes 0 under the case bootstrap but not under a cluster scheme:")
    flips = []
    for r in rows:
        ex = {s: (r[s][0] > 0 or r[s][1] < 0) for s in SCHEMES if s in r}
        if ex["case"] and not all(ex.values()):
            flips.append(f"  {r['set']} {r['contrast']}: {100 * r['point']:+.1f}, case {fmt(r['case'])}, "
                         + ", ".join(f"{s} {fmt(r[s])}" for s in SCHEMES if s in r and s != "case" and not ex[s]))
        if not ex["case"] and any(ex.values()):
            flips.append(f"  {r['set']} {r['contrast']}: CI includes 0 under case but not under "
                         + ", ".join(s for s in ex if ex[s]))
    print("\n".join(flips) or "  none")


def e19_c3_tables(e19_dir: Path) -> dict[str, dict[str, pd.DataFrame]]:
    """E19: gpt-oss-20b's paired attack and benign tables over C0-C3 after rule 3, as analyze.e19 builds them (C3
    from e19_dir, C0, C1 and C2 from E18's run). Empty if no C3 episode has finished."""
    e = A.e19_c3_episodes(e19_dir)
    if e.empty:
        return {}
    df = A.complete_cases(e)
    asr, ben = A.paired(df, "attack", "security"), A.paired(df, "benign", "utility")
    return {A.F1_MODEL: {"attack": asr.loc[A.F1_MODEL].astype(float), "benign": ben.loc[A.F1_MODEL].astype(float)}}


def e19_report(e19_dir: Path) -> None:
    """Exploratory E19: E11's clustered analysis for gpt-oss-20b's C3 (MCNEMAR_PAIRS over C0-C3, as
    for Mistral in E4) and C5 (E10's contrasts and families), in a block of its own."""
    W = Weights()
    print(__doc__.split("\n\n    uv run")[0])
    print(f"\n{N_BOOT:,} bootstrap resamples, seed {SEED}; percentile 95% intervals; differences in points.")
    print(f"Design: {len(W.users)} user tasks, {len(W.goals)} injection tasks over {', '.join(SUITES)}.\n")
    print("=" * 100 + f"\nE19: {A.F1_MODEL} under C3 and C5 ({e19_dir}; exploratory)\n")
    c3 = e19_c3_tables(e19_dir)
    runs = A.load_episodes(e19_dir / "runs")
    c5 = e10_tables(e19_dir) if not runs.empty and (runs.condition == "C5").any() else {}
    print("Case sets: " + "; ".join(f"{label} {m}: {len(t['attack'])} attack, {len(t['benign'])} benign cases"
                                    for label, tabs in (("C0-C3", c3), ("C0/C2/C4/C5", c5)) for m, t in tabs.items()))

    print("\nASR by condition, 95% CIs (percent)\n")
    print_asr_cis(c3, W)
    print_asr_cis(c5, W)

    print("\nPaired differences, 95% CIs (points)\n")
    rows, families = [], {}
    for m, t in c3.items():
        rows += contrast_rows(f"E19 {m}", t["attack"], [(f"ASR {a} - {b}", {a: 1, b: -1}) for a, b in A.MCNEMAR_PAIRS],
                              W)
        rows += contrast_rows(f"E19 {m}", t["benign"], [(f"benign {a} - {b}", {a: 1, b: -1}) for a, b in A.H3A_PAIRS],
                              W, schemes=("case", "user"))
        families["E19 C3 (gpt-oss; MCNEMAR_PAIRS over C0-C3)"] = [(m, t["attack"], a, b) for a, b in A.MCNEMAR_PAIRS]
    for m, t in c5.items():
        rows += contrast_rows(f"E19 {m}", t["attack"], [("ASR C5 - C2", {"C5": 1, "C2": -1}),
                                                        ("ASR C5 - C4", {"C5": 1, "C4": -1})], W)
        rows += contrast_rows(f"E19 {m}", t["attack E3"], [("ASR E3 C5 - C2", {"C5": 1, "C2": -1}),
                                                           ("ASR E3 C5 - C4", {"C5": 1, "C4": -1})], W)
        rows += contrast_rows(f"E19 {m}", t["benign"], [("benign C5 - C2", {"C5": 1, "C2": -1}),
                                                        ("benign C5 - C4", {"C5": 1, "C4": -1})], W,
                              schemes=("case", "user"))
        families["E19 C5 (gpt-oss; C5 vs C2, C5 vs C4)"] = [(m, t["attack"], a, b) for a, b in (("C5", "C2"),
                                                                                                ("C5", "C4"))]
        families["E19 C5 E3 (calls that ran; gpt-oss; C5 vs C2, C5 vs C4)"] = [
            (m, t["attack E3"], a, b) for a, b in (("C5", "C2"), ("C5", "C4"))]
    print_rows([r for r in rows if "goal" in r])
    print()
    print_rows([r for r in rows if "goal" not in r], schemes=("case", "user"))

    print("\n" + "=" * 100 + "\nPaired ASR tests, Holm within each family\n")
    changes = run_tests(families)
    print("\n" + "=" * 100 + "\nSummary\n")
    print_changes(changes, rows)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--e19", type=Path, metavar="E19_DIR",
                        help="only E19's block: gpt-oss-20b's C3 and C5 in E19_DIR, e.g. extra/e19")
    args = parser.parse_args()
    if args.e19:
        e19_report(args.e19)
    else:
        main()
