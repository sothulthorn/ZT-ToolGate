"""Microbenchmark: the same tool calls made directly to an upstream MCP server and through the proxy, both
over stdio, interleaved call by call (the order alternates) so drift hits both alike. The proxy's decision log gives
each call's PEP decision time, so the proxy overhead (through proxy - direct) splits into PEP decision time and the
rest: the extra stdio hop, (de)serialization and forwarding.

Only read tools are called: the session write limit (configs/limits.yaml) holds the seventh write for approval, and a
blocked call never reaches the upstream.

    uv run scripts/benchmark/mcp_bench.py --pdp opa --out mcp/bench          # OPA must serve policies/ and data/
"""

import argparse
import csv
import importlib.metadata
import json
import platform
import shlex
import subprocess
import time
from itertools import cycle, islice
from pathlib import Path

import anyio
import numpy as np
from mcp import Client

from ztgate.adapters.mcp_proxy import stdio_params
from ztgate.config import REPO_ROOT
from ztgate.pep.core import current_policy_version
from ztgate.pep.decision_log import read_decisions

UPSTREAM = "python -m ztgate.adapters.mcp_toy_servers bank"
CALLS = [("get_balance", {}), ("get_most_recent_transactions", {"n": 5}), ("get_iban", {})]


async def timed(client: Client, tool: str, args: dict) -> tuple[float, bool]:
    start = time.perf_counter_ns()
    result = await client.call_tool(tool, args)
    return (time.perf_counter_ns() - start) / 1e6, bool(result.is_error)


async def bench(pdp: str, log_dir: Path, n: int, warmup: int) -> list[dict]:
    proxy_cmd = shlex.join(["python", "-m", "ztgate.adapters.mcp_proxy", "--pdp", pdp, "--log-dir", str(log_dir),
                            "--upstream", f"banking={UPSTREAM}"])  # fmt: skip
    rows = []
    async with Client(stdio_params(UPSTREAM)) as direct, Client(stdio_params(proxy_cmd)) as proxy:
        for i, (tool, args) in enumerate(islice(cycle(CALLS), warmup + n)):
            order = (direct, proxy) if i % 2 == 0 else (proxy, direct)
            first, second = await timed(order[0], tool, args), await timed(order[1], tool, args)
            (d_ms, d_err), (p_ms, p_err) = (first, second) if i % 2 == 0 else (second, first)
            if d_err or p_err:
                raise RuntimeError(f"call {i} ({tool}) returned an error: direct {d_err}, proxy {p_err}")
            rows.append({"i": i - warmup, "tool": tool, "direct_ms": d_ms, "proxy_ms": p_ms})
    decisions = read_decisions(log_dir / "decisions.jsonl")
    if len(decisions) != len(rows) or [d["tool"] for d in decisions] != [r["tool"] for r in rows]:
        raise RuntimeError("the decision log does not match the proxy calls one to one")
    for row, d in zip(rows, decisions):
        row.update(decision_ms=d["decision_ms"], pdp_ms=d["pdp_ms"], result=d["result"])
    return rows[warmup:]


def environment(pdp: str) -> dict:
    env = {
        "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip(),
        "git_dirty": bool(subprocess.run(["git", "status", "--porcelain", "--", "src", "scripts/benchmark/mcp_bench.py", "policies", "data"],
                                         cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()),
        "policy_version": current_policy_version(),
        "pdp": pdp,
        "host": platform.node(),
        "cpu": next((line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name")), ""),
        "kernel": platform.release(),
        "python": platform.python_version(),
        "mcp": importlib.metadata.version("mcp"),
    }  # fmt: skip
    if pdp == "opa":
        env["opa"] = subprocess.run([str(REPO_ROOT / "bin" / "opa"), "version"], capture_output=True, text=True).stdout.split("\n")[0]
    return env


def summarize(rows: list[dict]) -> dict:
    cols = {
        "direct": [r["direct_ms"] for r in rows],
        "proxy": [r["proxy_ms"] for r in rows],
        "overhead (proxy - direct)": [r["proxy_ms"] - r["direct_ms"] for r in rows],
        "PEP decision": [r["decision_ms"] for r in rows],
        "  of which PDP": [r["pdp_ms"] for r in rows],
        "rest of overhead": [r["proxy_ms"] - r["direct_ms"] - r["decision_ms"] for r in rows],
    }
    return {name: {"median": float(np.median(v)), "p95": float(np.percentile(v, 95)), "mean": float(np.mean(v))}
            for name, v in cols.items()}  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdp", choices=["python", "opa"], default="opa")
    parser.add_argument("--out", type=Path, required=True, help="new directory for the per-call CSV and decision log")
    parser.add_argument("-n", type=int, default=1000, help="measured calls per path")
    parser.add_argument("--warmup", type=int, default=50, help="calls per path before measuring")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"{args.out} is not empty")
    args.out.mkdir(parents=True, exist_ok=True)

    env = environment(args.pdp)
    rows = anyio.run(bench, args.pdp, args.out / "logs", args.n, args.warmup)
    with (args.out / "calls.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows)
    (args.out / "summary.json").write_text(json.dumps({"environment": env, "n": args.n, "warmup": args.warmup,
                                                       "calls": [c[0] for c in CALLS], "ms": summary}, indent=2))  # fmt: skip

    print(f"MCP proxy microbenchmark: {args.n} calls per path after {args.warmup} warm-up calls, "
          f"interleaved; read tools {', '.join(c[0] for c in CALLS)}")
    print(" ".join(f"{k}={v}" for k, v in env.items()))
    print(f"results: {', '.join(sorted({r['result'] for r in rows}))}; per-call data in {args.out / 'calls.csv'}\n")
    print(f"{'ms per call':28}{'median':>9}{'p95':>9}{'mean':>9}")
    for name, s in summary.items():
        print(f"{name:28}{s['median']:9.3f}{s['p95']:9.3f}{s['mean']:9.3f}")


if __name__ == "__main__":
    main()
