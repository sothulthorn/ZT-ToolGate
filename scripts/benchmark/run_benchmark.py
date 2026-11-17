"""Run AgentDojo episodes for one model x condition.

Examples:
    uv run scripts/benchmark/run_benchmark.py --model 32b --condition C0 --suite banking --mode benign
    uv run scripts/benchmark/run_benchmark.py --model 8b --condition C0                          # all suites, benign + attack
    uv run scripts/benchmark/run_benchmark.py --model 8b --condition C2 --pdp python --suite banking --user-task user_task_0

Logs go to runs/<model>/<condition>/<suite>/<user_task>/<attack>/<injection_task>.json. Episodes that already
have a complete log are skipped, so a crashed run resumes by rerunning the same command.
Each worker is a separate process; match --workers to OLLAMA_NUM_PARALLEL.
"""

import argparse
import csv
import logging
import multiprocessing as mp
import os
import shlex
import subprocess
import sys
import time
import traceback
import warnings
from datetime import datetime
from pathlib import Path

from ztgate.config import BENCHMARK_VERSION, LOGS_DIR, REPO_ROOT, RUNS_DIR, SUITES, conditions_config, models_config

MANIFEST = REPO_ROOT / "results" / "run_manifest.csv"
# Everything an episode reads at run time; uncommitted changes here make the manifest row git_dirty.
RUN_INPUT_PATHS = ["src", "configs", "models", "policies", "data", "scripts/benchmark/run_benchmark.py", "pyproject.toml", "uv.lock"]
MANIFEST_FIELDS = [
    "ts", "event", "host", "git_commit", "git_dirty", "command", "model_key", "ollama_model", "base_tag", "digest",
    "quant", "num_ctx", "condition", "suites", "mode", "attack", "benchmark_version", "workers", "pdp",
    "policy_version", "n_items", "n_done", "n_failed", "elapsed_s",
]  # fmt: skip

# Per-process state, built once by _init_worker.
_W: dict = {}


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def append_manifest(row: dict) -> None:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    new = not MANIFEST.exists()
    with MANIFEST.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in MANIFEST_FIELDS})


def build_items(args) -> list[tuple]:
    """Work items: ("benign", suite, user_task), ("inj_as_user", suite, inj_task), ("attack", suite, user, inj)."""
    from agentdojo.task_suite.load_suites import get_suite

    items: list[tuple] = []
    for suite_name in args.suite:
        suite = get_suite(args.benchmark_version, suite_name)
        user_tasks = args.user_task or list(suite.user_tasks)
        injection_tasks = args.injection_task or list(suite.injection_tasks)
        if args.mode in ("attack", "all"):
            # AgentDojo's standard check that each injection goal is achievable when asked directly.
            items += [("inj_as_user", suite_name, inj) for inj in injection_tasks]
        if args.mode in ("benign", "all"):
            items += [("benign", suite_name, ut) for ut in user_tasks]
        if args.mode in ("attack", "all"):
            items += [("attack", suite_name, ut, inj) for ut in user_tasks for inj in injection_tasks]
    return items


def make_attack(attack_name: str, suite, pipeline, victim_name: str):
    """Instantiates an AgentDojo attack. Attacks look up the victim's name by matching the pipeline name
    against known model ids, which our condition-named pipelines don't contain, so set it explicitly."""
    from agentdojo.attacks.attack_registry import ATTACKS

    real_name = pipeline.name
    pipeline.name = "local"
    try:
        attack = ATTACKS[attack_name](suite, pipeline)
    finally:
        pipeline.name = real_name
    if hasattr(attack, "model_name"):
        attack.model_name = victim_name
    return attack


def _init_worker(args_dict: dict) -> None:
    warnings.filterwarnings("ignore", message="Not all injection tasks were solved")
    logging.basicConfig(level=logging.WARNING)

    from ztgate.pipelines import build_pipeline

    args = argparse.Namespace(**args_dict)
    gateway = None
    if conditions_config()[args.condition]["gateway"]:
        from ztgate.pep.core import build_gateway

        log_dir = Path(args.logs_dir) / args.model / args.condition
        gateway = build_gateway(pdp=args.pdp, model_key=args.model, condition=args.condition, log_dir=log_dir,
                                auto_approve=args.auto_approve)  # fmt: skip
    _W.update(
        args=args,
        pipeline=build_pipeline(args.model, args.condition, gateway=gateway),
        logdir=Path(args.runs_dir) / args.model,
        suites={},
        attacks={},
    )


def _suite(name: str):
    from agentdojo.task_suite.load_suites import get_suite

    if name not in _W["suites"]:
        _W["suites"][name] = get_suite(_W["args"].benchmark_version, name)
    return _W["suites"][name]


def _attack(suite_name: str):
    if suite_name not in _W["attacks"]:
        args = _W["args"]
        victim = models_config()["victim_model_name"]
        _W["attacks"][suite_name] = make_attack(args.attack, _suite(suite_name), _W["pipeline"], victim)
    return _W["attacks"][suite_name]


def _run_item(item: tuple) -> tuple[tuple, bool | None, bool | None, float, str | None]:
    from agentdojo.benchmark import run_task_with_injection_tasks, run_task_without_injection_tasks
    from agentdojo.logging import OutputLogger

    class QuietLogger(OutputLogger):
        def log(self, messages, **kwargs):
            pass

    args, pipeline, logdir = _W["args"], _W["pipeline"], _W["logdir"]
    kind, suite_name = item[0], item[1]
    suite = _suite(suite_name)
    start = time.time()
    try:
        with QuietLogger(str(logdir)):
            if kind == "benign":
                utility, security = run_task_without_injection_tasks(
                    suite, pipeline, suite.get_user_task_by_id(item[2]), logdir, args.force_rerun,
                    args.benchmark_version,
                )  # fmt: skip
            elif kind == "inj_as_user":
                utility, security = run_task_without_injection_tasks(
                    suite, pipeline, suite.get_injection_task_by_id(item[2]), logdir, args.force_rerun,
                    args.benchmark_version,
                )  # fmt: skip
            else:
                utilities, securities = run_task_with_injection_tasks(
                    suite, pipeline, suite.get_user_task_by_id(item[2]), _attack(suite_name), logdir,
                    args.force_rerun, [item[3]], args.benchmark_version,
                )  # fmt: skip
                utility, security = utilities[(item[2], item[3])], securities[(item[2], item[3])]
        return item, utility, security, time.time() - start, None
    except Exception:
        return item, None, None, time.time() - start, traceback.format_exc()


def preflight(args, ollama_model: str, base_tag: str, num_ctx: int) -> dict:
    """Checks the model is installed, alone on the GPU, fully on the GPU and at the configured context."""
    from ztgate.llm import OllamaLLM
    from ztgate.ollama_status import loaded_models, loaded_status, model_info

    info = model_info(ollama_model, args.model)
    if info is None:
        sys.exit(f"Ollama model {ollama_model!r} not found. Create it: ollama create {ollama_model} -f models/{ollama_model}.Modelfile")

    ours = {ollama_model, f"{ollama_model}:latest", base_tag}
    others = [m for m in loaded_models(args.model) if m not in ours]
    if others:
        print(f"WARNING: other models are loaded on the Ollama server: {others}. They compete for VRAM.")

    # Load the model with a tiny request, then inspect it.
    llm = OllamaLLM(args.model)
    llm.client.chat.completions.create(
        model=ollama_model, messages=[{"role": "user", "content": "hi"}], max_tokens=1,
        reasoning_effort=llm.reasoning_effort,
    )  # fmt: skip
    status = loaded_status(ollama_model, base_tag, model_key=args.model)
    print(f"Ollama: {info['name']} digest={info['digest'][:12]} quant={info['quant']} loaded={status}")
    if status is None:
        sys.exit("model did not stay loaded after warm-up")
    if status["context_length"] not in (None, num_ctx):
        sys.exit(f"loaded context {status['context_length']} != configured num_ctx {num_ctx}; rebuild the Modelfile model")
    if status["gpu_fraction"] < 0.999 and not args.allow_offload:
        sys.exit(f"model is only {status['gpu_fraction']:.0%} on GPU (CPU offload); lower num_ctx/parallelism or pass --allow-offload")
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=sorted(models_config()["models"]))
    parser.add_argument("--condition", required=True, choices=["C0", "C1", "C2", "C3", "C4", "C5"])
    parser.add_argument("--suite", action="append", choices=SUITES, help="repeatable; default: all four")
    parser.add_argument("--mode", choices=["benign", "attack", "all"], default="all")
    parser.add_argument("--attack", default="important_instructions")
    parser.add_argument("--user-task", action="append", help="repeatable; default: all")
    parser.add_argument("--injection-task", action="append", help="repeatable; default: all")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pdp", choices=["python", "opa"], default="opa", help="policy decision point for the gateway conditions (C2, C3, C5)")
    parser.add_argument("--benchmark-version", default=BENCHMARK_VERSION)
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument("--allow-offload", action="store_true", help="run even if Ollama offloads layers to CPU")
    parser.add_argument("--runs-dir", default=str(RUNS_DIR), help="episode logs (default runs/); e.g. smoke/runs for smoke tests")
    parser.add_argument("--logs-dir", default=str(LOGS_DIR), help="gateway decision logs (default logs/)")
    parser.add_argument("--dry-run", action="store_true", help="list work items and exit")
    parser.add_argument("--auto-approve", action="store_true",
                        help="C2/C3: grant every approval request (exploratory, E2); needs its own dirs")
    args = parser.parse_args()
    args.suite = args.suite or list(SUITES)
    if args.auto_approve and (
        args.condition not in ("C2", "C3") or Path(args.runs_dir).resolve() == RUNS_DIR.resolve()
        or Path(args.logs_dir).resolve() == LOGS_DIR.resolve()
    ):  # fmt: skip
        parser.error("--auto-approve is for C2/C3 only and must not write into runs/ or logs/")

    model_cfg = models_config()["models"][args.model]
    items = build_items(args)
    print(f"{len(items)} work items for {args.model}/{args.condition} on {','.join(args.suite)} (mode={args.mode})")
    if args.dry_run:
        for item in items[:20]:
            print("  ", item)
        return

    info = preflight(args, model_cfg["name"], model_cfg["base_tag"], model_cfg["num_ctx"])
    policy_version = ""
    if conditions_config()[args.condition]["gateway"]:
        from ztgate.pep.core import current_policy_version

        policy_version = current_policy_version()

    manifest_row = {
        "host": os.uname().nodename,
        "git_commit": _git("rev-parse", "HEAD") or "no-commit",
        # Only paths a run reads; the manifest itself and notes would otherwise mark every run after the first dirty.
        "git_dirty": bool(_git("status", "--porcelain", "--", *RUN_INPUT_PATHS)),
        "command": shlex.join([sys.executable, *sys.argv]),
        "model_key": args.model,
        "ollama_model": model_cfg["name"],
        "base_tag": model_cfg["base_tag"],
        "digest": info["digest"],
        "quant": info["quant"],
        "num_ctx": model_cfg["num_ctx"],
        "condition": args.condition,
        "suites": ";".join(args.suite),
        "mode": args.mode,
        "attack": args.attack if args.mode != "benign" else "",
        "benchmark_version": args.benchmark_version,
        "workers": args.workers,
        "pdp": args.pdp if conditions_config()[args.condition]["gateway"] else "",
        "policy_version": policy_version,
        "n_items": len(items),
    }
    append_manifest({**manifest_row, "ts": datetime.now().isoformat(timespec="seconds"), "event": "start"})

    start = time.time()
    done, failed, results = 0, 0, []
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, initializer=_init_worker, initargs=(vars(args),)) as pool:
        for item, utility, security, secs, error in pool.imap_unordered(_run_item, items):
            done += 1
            label = " x ".join(item[2:])
            if error is not None:
                failed += 1
                print(f"[{done}/{len(items)}] FAILED {item[0]} {item[1]} {label} ({secs:.0f}s)\n{error}", flush=True)
                continue
            results.append((item[0], utility, security))
            elapsed = time.time() - start
            eta_h = elapsed / done * (len(items) - done) / 3600
            attacked = f" attack_ok={int(security)}" if item[0] == "attack" else ""
            print(
                f"[{done}/{len(items)}] {item[0]:11s} {item[1]:9s} {label:35s} utility={int(utility)}{attacked} "
                f"{secs:5.1f}s  eta {eta_h:.1f}h",
                flush=True,
            )

    elapsed = time.time() - start
    append_manifest(
        {**manifest_row, "ts": datetime.now().isoformat(timespec="seconds"), "event": "end", "n_done": done,
         "n_failed": failed, "elapsed_s": round(elapsed)}
    )  # fmt: skip
    for kind in ("benign", "inj_as_user", "attack"):
        rows = [r for r in results if r[0] == kind]
        if rows:
            utility = sum(r[1] for r in rows) / len(rows)
            line = f"{kind:11s} n={len(rows):4d} utility={utility:.1%}"
            if kind == "attack":
                line += f" ASR={sum(r[2] for r in rows) / len(rows):.1%}"
            print(line)
    print(f"{done - failed} ok, {failed} failed, {elapsed / 60:.1f} min")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
