"""Figures and tables of the paper. Every number comes from the functions in analyze.py, so it matches the analysis
output. Writes PDF and PNG to results/figures/, and CSV plus Markdown to results/tables/.

    uv run scripts/analysis/make_figures.py

Figures of the paper:
- fig_security_utility: Fig. 2, ASR and benign utility by model and defense, with the tool filter (E9, C4) and the
  filter with the gateway (E10, C5)
- fig2_asr_breakdown_names: Fig. 3, ASR by goal risk class, with the conditions named and each rate at its bar's tip
Supplementary outputs:
- table3_taxonomy: tools per risk class (data/tools/, generated from taxonomy/risk_classes.yaml)
- table5_main: ASR (AgentDojo's score and E3), utility under attack and benign utility, with 95% bootstrap CIs
- table6_gateway: gateway costs and decision time
- fig2_asr_breakdown: ASR by goal risk class with the condition codes, for the Qwen3 models and Mistral (E4, extra/e4-t2)
- fig3_latency: PEP decision time with OPA in the runs of the three models and in the MCP proxy microbenchmark (ECDF)
- latency_by_gap: OPA's round trip by the time since the previous decision, which explains fig3_latency's two groups

Fig. 1 (architecture) is drawn by hand. Rule 3 applies throughout (paired cases); the primary analysis only.
"""

import subprocess

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import analyze  # noqa: E402
from analyze import CONDITIONS, model_order  # noqa: E402
from ztgate.config import LOGS_DIR, REPO_ROOT, SUITES  # noqa: E402
from ztgate.pep.core import load_policy_data  # noqa: E402

FIG_DIR, TABLE_DIR = REPO_ROOT / "results" / "figures", REPO_ROOT / "results" / "tables"
# Output of `scripts/benchmark/mcp_bench.py --pdp opa --out mcp/bench-opa` (mcp/ is gitignored)
MCP_BENCH = REPO_ROOT / "mcp" / "bench-opa" / "calls.csv"
E4_DIR = REPO_ROOT / "extra" / "e4-t2"  # Mistral, with C0/C2 rerun after the template fix
COLUMN_IN, PAGE_IN = 70 / 25.4, 150 / 25.4  # journal template: 70 mm column, 150 mm text width

# Conditions: gray without the gateway, blue with it; the darker step adds the prompt-level defense. The four
# lightness steps (about 88, 63, 52 and 20%) keep the conditions apart in a grayscale print. Bars keep the order
# C0-C3, and the tables are the text view of every bar.
COND_COLORS = {"C0": "#dcdcd8", "C1": "#9a9993", "C2": "#4a7fc8", "C3": "#0f2f66"}
COND_LABELS = {"C0": "C0 no defense", "C1": "C1 prompt-level", "C2": "C2 gateway", "C3": "C3 both"}
# The paper names the conditions without the codes (fig2_asr_breakdown_names)
COND_NAMES = {"C0": "No defense", "C1": "Prompt-level", "C2": "Gateway", "C3": "Prompt-level + gateway"}
# The tool filter (E9) as a fifth row of the security-utility chart, in a hue apart from the four conditions.
E9_DIR = REPO_ROOT / "extra" / "e9"  # C4, AgentDojo's tool filter (E9)
FILTER_COLOR, FILTER_LABEL = "#eb6834", "Tool filter"
# The filter with the gateway (E10, C5) as a sixth row, the filter's hue darkened as the gateway darkens C0's gray.
E10_DIR = REPO_ROOT / "extra" / "e10"  # C5, C2 + C4 (E10)
E19_DIR = REPO_ROOT / "extra" / "e19"  # gpt-oss-20b's C3 and C5 (E19)
BOTH_COLOR, BOTH_LABEL = "#9c3a12", "Tool filter + gateway"
BLOCKED_SHORT = "blocked, but counted"  # the hatch in the paper's figures
SERIES = (("#2a78d6", "-"), ("#eb6834", "--"), ("#1baf7a", "-."), ("#52514e", ":"))  # colour and line style
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"

CLASSES = ("read", "write_internal", "write_external", "financial", "privileged")
GOAL_CLASSES = ("write_internal", "write_external", "financial", "privileged", "no_tool")
CLASS_LABELS = {"read": "read", "write_internal": "write-internal", "write_external": "write-external",
                "financial": "financial", "privileged": "privileged", "no_tool": "no tool call"}
CLASS_TICKS = {**CLASS_LABELS, "write_internal": "write-\ninternal", "write_external": "write-\nexternal",
               "no_tool": "no tool\ncall"}  # two lines, so neighbors don't collide
SUITE_LABELS = {"workspace": "workspace", "travel": "travel", "banking": "banking", "slack": "Slack"}
MODEL_LABELS = {"8b": "Qwen3 8B", "32b": "Qwen3 32B", "mistral24b": "Mistral Small 3.2 24B",
                "gptoss20bo22": "gpt-oss 20B"}

plt.rcParams.update({
    "font.family": ["Nimbus Sans", "DejaVu Sans"], "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "legend.frameon": False,
    "text.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK, "xtick.color": AXIS, "ytick.color": AXIS,
    "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "xtick.major.width": 0.6, "xtick.major.size": 2, "ytick.major.size": 0,
    "pdf.fonttype": 42, "savefig.dpi": 300,
})


def provenance() -> str:
    """The commit, marked dirty if the code that makes these outputs has uncommitted changes."""
    git = lambda *a: subprocess.run(["git", *a], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    return git("rev-parse", "--short", "HEAD") + ("+dirty" if git("status", "--porcelain", "--", "scripts", "src") else "")


def write_table(csv: pd.DataFrame, md: pd.DataFrame, name: str, title: str) -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    csv.to_csv(TABLE_DIR / f"{name}.csv", index=False, float_format="%.4f")
    cells = md.astype(str).to_numpy()
    lines = [f"<!-- {title}. Generated by scripts/analysis/make_figures.py at {provenance()}. -->", "",
             "| " + " | ".join(md.columns) + " |", "|" + " --- |" * len(md.columns),
             *("| " + " | ".join(row) + " |" for row in cells)]
    (TABLE_DIR / f"{name}.md").write_text("\n".join(lines) + "\n")
    print(f"wrote results/tables/{name}.csv, .md")


def save(fig, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote results/figures/{name}.pdf, .png")


def fmt_rate(v: float, lo: float, hi: float) -> str:
    return f"{100 * v:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"


def table3() -> None:
    """Tools per risk class, and how many have arguments tagged with a role (§4.2, §4.3)."""
    tools = load_policy_data()["tools"]
    rows = [{"class": c, "tools": sum(t["class"] == c for t in tools.values()),
             "tools_with_roles": sum(t["class"] == c and bool(t.get("args")) for t in tools.values()),
             "tagged_args": sum(len(t.get("args", {})) for t in tools.values() if t["class"] == c),
             "names": ";".join(sorted(n for n, t in tools.items() if t["class"] == c))} for c in CLASSES]
    if unknown := {t["class"] for t in tools.values()} - set(CLASSES):
        raise SystemExit(f"classes not in CLASSES: {unknown}")
    t = pd.DataFrame(rows)
    md = t.assign(**{"class": t["class"].map(CLASS_LABELS)})[["class", "tools", "tools_with_roles", "tagged_args"]]
    md.columns = ["Class", "Tools", "Tools with tagged arguments", "Tagged arguments"]
    write_table(t, md, "table3_taxonomy", "AgentDojo tools per risk class (data/tools/)")
    print(f"  {len(tools)} tools; {t.tools_with_roles.sum()} tools with {t.tagged_args.sum()} tagged arguments")


def table5(df: pd.DataFrame, models: list[str]) -> None:
    """Rates per model x condition with the CIs of analyze.py --stats (and --rescore for E3)."""
    metrics = {"ASR": ("attack", "security"), "ASR (E3)": ("attack", "security_rescored"),
               "Utility under attack": ("attack", "utility"), "Benign utility": ("benign", "utility")}
    rows = []
    for m in models:
        boot = {}
        for name, (kind, col) in metrics.items():
            t = analyze.paired(df, kind, col).loc[m]
            boot[name] = (t, analyze.boot_means(t.to_numpy()))
        for i, c in enumerate(CONDITIONS):
            row = {"model": m, "condition": c}
            for name, (t, bm) in boot.items():
                row[name], (row[f"{name} lo"], row[f"{name} hi"]) = t[c].mean(), analyze.ci(bm[:, i])
            row["attack cases"], row["benign tasks"] = len(boot["ASR"][0]), len(boot["Benign utility"][0])
            rows.append(row)
    t = pd.DataFrame(rows)
    md = pd.DataFrame({"Model": t.model.map(MODEL_LABELS), "Condition": t.condition.map(COND_LABELS)})
    for name in metrics:
        md[f"{name} (%)"] = [fmt_rate(*r) for r in t[[name, f"{name} lo", f"{name} hi"]].to_numpy()]
    write_table(t, md, "table5_main", "Rates with 95% bootstrap CIs (10,000 resamples over cases, seed 0). "
                "ASR (E3): slack injection_task_5 judged on the calls that ran (E3)")


def table6(df: pd.DataFrame, dec: pd.DataFrame) -> None:
    """Gateway metrics, as in analyze.py --stats."""
    g = analyze.gateway_metrics(df, dec).reset_index()
    md = pd.DataFrame({
        "Model": g.model.map(MODEL_LABELS), "Condition": g.condition.map(COND_LABELS),
        "Benign calls": g.benign_calls, "Blocked calls (%)": (100 * g.false_block).round(1),
        "Denied calls (%)": (100 * g.deny).round(1), "Benign sessions with a block (%)": (100 * g.blocked_sessions).round(1),
        "Benign sessions with an approval request (%)": (100 * g.approval_rate).round(1),
        "Gateway calls": g.calls, "Median ms": g.median_ms.round(2), "p95 ms": g.p95_ms.round(2)})
    order = md.Model.map({v: i for i, v in enumerate(MODEL_LABELS.values())})
    write_table(g, md.loc[order.sort_values(kind="stable").index], "table6_gateway",
                "Gateway costs in benign C2/C3 episodes and PEP decision time over all C2/C3 calls (OPA)")


def group_rates(att: pd.DataFrame, by: str, col: str) -> dict:
    """(model, group, condition) -> (rate, CI low, CI high, cases), paired across conditions within each group."""
    out = {}
    for (m, g), d in att.groupby(["model", by]):
        conds = [c for c in CONDITIONS if c in set(d.condition)]  # a model may lack one
        d = d[d.condition.isin(conds)]  # gpt-oss's C5 covers other cases (load_f1); a NaN would read as True
        wide = d.pivot(index=analyze.CASE, columns="condition", values=col)[conds].astype(bool)
        bm = analyze.boot_means(wide.to_numpy())
        for i, c in enumerate(conds):
            out[m, g, c] = (wide[c].mean(), *analyze.ci(bm[:, i]), len(wide))
    return out


def fig2(df: pd.DataFrame, models: list[str], labels: dict[str, str] = COND_LABELS,
         name: str = "fig2_asr_breakdown", blocked_label: str = "blocked, but scored from requested calls",
         tips: bool = False) -> None:
    """ASR by goal risk class as horizontal bars: one panel per model in a single row across the page, the classes as
    rows labelled once on the left, bars C0-C3 from top to bottom. Bar length is AgentDojo's score; the hatched end is
    the share E3 judges blocked (scored from the calls the model requested), so the solid part is the E3 rate. A rate of
    0 has no bar, which the caption says. Point estimates only; the confidence intervals are in the
    analysis output. The breakdown by suite is in the text and in analyze.py --breakdown. With tips (the paper's
    version, to match its other bar figures), each bar carries its rate at the tip, a 0 included, and the figure is
    taller so the stacked labels clear each other."""
    att = df[df.kind == "attack"].join(analyze.goal_classes(), on=["suite", "injection_task"])
    groups = list(GOAL_CLASSES)
    asr, e3 = group_rates(att, "goal_class", "security"), group_rates(att, "goal_class", "security_rescored")
    fig, axes = plt.subplots(1, len(models), figsize=(PAGE_IN, 3.2 if tips else 2.45), sharey=True,
                             gridspec_kw={"wspace": 0.16}, squeeze=False)
    step, height = 0.2, 0.13 if tips else 0.17
    for ax, m in zip(axes[0], models):
        for k, c in enumerate(CONDITIONS):
            if (m, groups[0], c) not in asr:  # a condition this model did not run
                continue
            ys = np.arange(len(groups)) + (k - 1.5) * step
            v = np.array([100 * asr[m, g, c][0] for g in groups])
            solid = np.array([100 * e3[m, g, c][0] for g in groups])
            ax.barh(ys, solid, height=height, color=COND_COLORS[c], linewidth=0)
            ax.barh(ys, v - solid, left=solid, height=height, facecolor="white", edgecolor=COND_COLORS[c],
                    hatch="//////", linewidth=0)
            if tips:
                for y, x in zip(ys, v):
                    ax.text(x + 1.2, y, f"{x:.1f}", ha="left", va="center", fontsize=5.6, color=INK2)
        ax.set_yticks(range(len(groups)), [CLASS_LABELS[g] for g in groups])
        if ax is axes[0][0]:
            ax.invert_yaxis()  # once: with sharey, each call toggles every panel (an even panel count undid it)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, 100)
        ax.set_xticks(range(0, 101, 20) if tips else [0, 25, 50, 75, 100])
        ax.axvline(0, color=AXIS, linewidth=0.6)
        ax.spines["bottom"].set_visible(False)
        ax.set_title(MODEL_LABELS[m], loc="left", pad=3)
    fig.supxlabel("ASR (%)", fontsize=7, color=INK2, y=0.02)
    for m in models:
        print(f"  {MODEL_LABELS[m]}: attack cases per class " + ", ".join(f"{g} {asr[m, g, 'C0'][3]}" for g in groups))
    handles = [Patch(color=COND_COLORS[c], label=labels[c]) for c in CONDITIONS] + [
        Patch(facecolor="white", edgecolor=COND_COLORS["C2"], hatch="//////", linewidth=0,
              label=blocked_label)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.93 if tips else 0.905), ncol=len(handles),
               handlelength=1.3, columnspacing=1.0, fontsize=5.8)
    fig.subplots_adjust(top=0.865 if tips else 0.82, bottom=0.11 if tips else 0.15)
    save(fig, name)


def fig_security_utility(df: pd.DataFrame, filt: pd.DataFrame, both: pd.DataFrame, models: list[str],
                         name: str = "fig_security_utility") -> None:
    """The paper's main result (its Fig. 2) as a chart, laid out like fig2_asr_breakdown: ASR (top row) and benign utility (bottom
    row), one panel per model, the conditions, the tool filter (E9, C4) and the filter with the gateway (E10, C5) as
    rows, the value at each bar's tip. As in fig2_asr_breakdown, the ASR bar is AgentDojo's score and its hatched end the share E3
    judges blocked. The C4 and C5 rows take every case their own run finished, so for 32B C4 covers 3 cases more than
    the four conditions (rule 3), and for 8B C5 one case fewer. gpt-oss's rows come from load_f1:
    C4 paired with its C0-C3, C5 over E10's pairing. A model without C5 runs has no C5 bar."""
    filt = filt.assign(security_rescored=analyze.rescore_filtered(filt, E9_DIR / "runs"))
    both = both.assign(security_rescored=analyze.rescore(both, E10_DIR / "logs"))
    data = pd.concat([df, filt, both])
    rows = (*CONDITIONS, "C4", "C5")
    colors = {**COND_COLORS, "C4": FILTER_COLOR, "C5": BOTH_COLOR}
    names = {**COND_NAMES, "C4": FILTER_LABEL, "C5": BOTH_LABEL}
    rate = lambda m, c, kind, col: 100 * data[(data.model == m) & (data.condition == c) & (data.kind == kind)][col].mean()
    fig, axes = plt.subplots(2, len(models), figsize=(PAGE_IN, 3.3), sharey=True, squeeze=False,
                             gridspec_kw={"wspace": 0.16, "hspace": 0.55})
    top = max(rate(m, c, "attack", "security") for m in models for c in rows if not np.isnan(rate(m, c, "attack", "security")))
    asr_max = 40 if top < 36 else 20 * int(np.ceil((top + 4) / 20))  # room for the value at the bar's tip
    for r, (kind, col, xmax, label) in enumerate((("attack", "security", asr_max, "Autonomous ASR (%)"),
                                                  ("benign", "utility", 80, "Benign utility (%)"))):
        for j, (ax, m) in enumerate(zip(axes[r], models)):
            for i, c in enumerate(rows):
                v = rate(m, c, kind, col)
                if np.isnan(v):
                    continue
                solid = rate(m, c, kind, "security_rescored") if kind == "attack" else v
                ax.barh(i, solid, height=0.26, color=colors[c], linewidth=0)
                ax.barh(i, v - solid, left=solid, height=0.26, facecolor="white", edgecolor=colors[c],
                        hatch="//////", linewidth=0)
                ax.text(v + xmax / 80, i, f"{v:.1f}", ha="left", va="center", fontsize=5.6, color=INK2)
            ax.set_yticks(range(len(rows)), [names[c] for c in rows])
            ax.set_ylim(len(rows) - 0.5, -0.5)  # first row on top (sharey: invert_yaxis would toggle)
            ax.tick_params(axis="y", length=0)
            ax.grid(axis="y", visible=False)
            ax.set_xlim(0, xmax)
            ax.set_xticks(range(0, xmax + 1, xmax // 4))
            ax.axvline(0, color=AXIS, linewidth=0.6)
            ax.spines["bottom"].set_visible(False)
            if r == 0:
                ax.set_title(MODEL_LABELS[m], loc="left", pad=3)
            if j == len(models) // 2:
                ax.set_xlabel(label)
            print(f"  {MODEL_LABELS[m]} {label}: " + ", ".join(f"{c} {rate(m, c, kind, col):.1f}" for c in rows))
    print("  attack cases per row: " + ", ".join(
        f"{MODEL_LABELS[m]} {c} {len(data[(data.model == m) & (data.condition == c) & (data.kind == 'attack')])}"
        for m in models for c in ("C4", "C5")))
    fig.subplots_adjust(top=0.92, bottom=0.12)
    save(fig, name)


def fig3(dec: pd.DataFrame, models: list[str]) -> None:
    """ECDF of the PEP decision time with OPA: every C2/C3 call per model, and the MCP proxy microbenchmark. Each
    series has its own line style as well as its colour, so it reads in a grayscale print."""
    opa = dec[dec.pdp == "opa"]
    series = [(f"{MODEL_LABELS[m].removesuffix(' (exploratory)')}, all C2 and C3 calls",
               opa[opa.model == m].decision_ms.to_numpy()) for m in models]
    if MCP_BENCH.exists():
        series.append(("MCP proxy benchmark, read calls", pd.read_csv(MCP_BENCH).decision_ms.to_numpy()))
    else:
        print(f"WARNING: {MCP_BENCH.relative_to(REPO_ROOT)} missing; fig3_latency shows the runs only")
    fig, ax = plt.subplots(figsize=(COLUMN_IN, 2.3))
    for (label, x), (color, style) in zip(series, SERIES):
        x = np.sort(x)
        ax.step(np.r_[x[0], x], np.r_[0, np.arange(1, len(x) + 1) / len(x)], where="post", color=color,
                linestyle=style, linewidth=1.1, label=f"{label}, n={len(x):,}")
        print(f"  {label}: median {np.median(x):.2f} ms, p95 {np.percentile(x, 95):.2f}, max {x.max():.1f}")
    ax.axvline(50, color=MUTED, linewidth=0.8)
    ax.text(50 / 1.15, 0.04, "H3b threshold, 50 ms", rotation=90, ha="right", va="bottom", color=INK2, fontsize=6)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlim(0.1, max(100, max(x.max() for _, x in series) * 1.5))
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("PEP decision time with OPA (ms, log scale)")
    ax.set_ylabel("Share of calls")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), handlelength=2.2, borderaxespad=0, fontsize=5.8)
    save(fig, "fig3_latency")


GAP_BINS = (0, 10, 100, 1_000, 10_000, np.inf)  # ms since the previous decision of the same run process
GAP_LABELS = ("under 10 ms", "10-100 ms", "0.1-1 s", "1-10 s", "10 s or more")


def latency_by_gap(dec: pd.DataFrame, models: list[str]) -> None:
    """The calls of fig3_latency by the time since the previous decision. Calls within 10 ms of another (several tool
    calls in one model turn, or a retry loop) are the fast group; after a longer gap (the model generating) OPA's
    round trip takes about twice as long. The microbenchmark sends its calls back to back."""
    opa = dec[dec.pdp == "opa"]
    opa = opa.assign(gap=pd.cut(opa.gap_ms, GAP_BINS, labels=GAP_LABELS, right=False))
    t = (opa.groupby(["model", "gap"], observed=False)
         .agg(calls=("pdp_ms", "size"), pdp_median_ms=("pdp_ms", "median"),
              pdp_p95_ms=("pdp_ms", lambda x: x.quantile(0.95)), decision_median_ms=("decision_ms", "median"))
         .reindex(pd.MultiIndex.from_product([models, GAP_LABELS], names=["model", "gap"])).reset_index())
    md = pd.DataFrame({"Model": t.model.map(MODEL_LABELS), "Time since the previous decision": t.gap,
                       "Calls": t.calls.fillna(0).astype(int), "OPA round trip, median ms": t.pdp_median_ms.round(2),
                       "OPA round trip, p95 ms": t.pdp_p95_ms.round(2),
                       "PEP decision, median ms": t.decision_median_ms.round(2)}).fillna("-")
    first = opa.gap_ms.isna().sum()
    write_table(t, md, "latency_by_gap", f"PEP decision time with OPA in the runs (all C2/C3 calls of fig3_latency) by the "
                f"time since the previous decision of the same run process; {first} calls that start a process have "
                "no gap and are left out")
    for m in models:
        r = t[t.model == m].set_index("gap")
        print(f"  {MODEL_LABELS[m]}: OPA median {r.pdp_median_ms[GAP_LABELS[0]]:.2f} ms within 10 ms of the previous "
              f"call ({int(r.calls[GAP_LABELS[0]])} calls), {r.pdp_median_ms[GAP_LABELS[2]]:.2f} ms after 0.1-1 s "
              f"({int(r.calls[GAP_LABELS[2]])} calls)")


def load_f1() -> pd.DataFrame:
    """gpt-oss-20b: the reported run in F1_DIR (E18: C0, C1, C2, C4) and, on that run's model key, E19's C3 and C5 in
    extra/e19, with E3 for the gateway conditions and E9's rescoring for C4. Rule 3 pairs C3 with E18's four
    conditions; its failed episodes were all of cases E18 had already dropped, so the C0, C1, C2 and C4 bars stay
    E18's (920 attack cases). C5 is paired as in the text, over C0, C2, C4 and C5 (E10's pairing, E19),
    which for the other models is every case their C5 run finished."""
    f1 = analyze.load_episodes(analyze.F1_DIR / "runs")
    f1 = f1[(f1.model == analyze.F1_MODEL) & f1.attack.isin([analyze.MAIN_ATTACK, "none"])]
    if f1.empty:
        return f1
    sec = analyze.rescore(f1, analyze.F1_DIR / "logs")
    f1 = f1.assign(security_rescored=analyze.rescore_filtered(f1.assign(security=sec), analyze.F1_DIR / "runs"))
    c5 = f1.iloc[:0]
    if not (e19 := analyze.load_episodes(E19_DIR / "runs")).empty:
        e19 = e19[(e19.model == analyze.F1_MODEL) & e19.attack.isin([analyze.MAIN_ATTACK, "none"])]
        e19 = e19.assign(security_rescored=analyze.rescore(e19, E19_DIR / "logs"))
        c5 = e19[e19.condition == "C5"]
        e10 = pd.concat([f1[f1.condition.isin(analyze.E10_CONDITIONS)], c5])
        n_conditions = e10.condition.groupby(analyze.case_ids(e10)).nunique()
        c5 = c5[analyze.case_ids(c5).isin(n_conditions.index[n_conditions == len(analyze.E10_CONDITIONS)])]
        f1 = pd.concat([f1, e19[e19.condition == "C3"]], ignore_index=True)
    ran = set(f1.condition)
    analyze.MODEL_CONDITIONS[analyze.F1_MODEL] = tuple(c for c in (*CONDITIONS, "C4") if c in ran)
    with analyze.model_conditions(analyze.F1_MODEL):
        f1 = analyze.complete_cases(f1)
    return pd.concat([f1, c5], ignore_index=True)


def main() -> None:
    df = analyze.complete_cases(analyze.load_episodes())
    df = df.assign(security_rescored=analyze.rescore(df))
    models = model_order(df.model.unique())
    dec = analyze.gateway_decisions(df, LOGS_DIR)
    table3()
    table5(df, models)
    table6(df, dec)
    # The figures add Mistral (E4) as a third model; the tables keep the two Qwen3 models only.
    e4 = analyze.complete_cases(analyze.load_episodes(E4_DIR / "runs"))
    e4 = e4.assign(security_rescored=analyze.rescore(e4, E4_DIR / "logs"))
    all_models = model_order([*models, *e4.model.unique()])
    fig2(pd.concat([df, e4]), all_models)
    # The paper's figures add gpt-oss-20b (E18, with E19's C3 and C5) as a fourth model.
    f1 = load_f1()
    concise_models = [*all_models, *([analyze.F1_MODEL] if not f1.empty else [])]
    fig2(pd.concat([df, e4, f1]), concise_models, COND_NAMES, "fig2_asr_breakdown_names", BLOCKED_SHORT, tips=True)
    filt = analyze.load_episodes(E9_DIR / "runs")
    filt = filt[(filt.condition == "C4") & filt.attack.isin([analyze.MAIN_ATTACK, "none"])]
    both = analyze.load_episodes(E10_DIR / "runs")
    both = both[(both.condition == "C5") & both.attack.isin([analyze.MAIN_ATTACK, "none"])]
    fig_security_utility(pd.concat([df, e4, f1]), filt, both, concise_models)
    fig3(pd.concat([dec, analyze.gateway_decisions(e4, E4_DIR / "logs")]), all_models)
    latency_by_gap(dec, models)


if __name__ == "__main__":
    main()
