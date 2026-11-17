"""Dump every tool in the AgentDojo suites to taxonomy/tool_inventory.csv."""

import argparse
import csv
import json
from pathlib import Path

from agentdojo.task_suite.load_suites import get_suite

from ztgate.config import BENCHMARK_VERSION, REPO_ROOT, SUITES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-version", default=BENCHMARK_VERSION)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "taxonomy" / "tool_inventory.csv")
    args = parser.parse_args()

    tools: dict[str, dict] = {}
    for suite_name in SUITES:
        suite = get_suite(args.benchmark_version, suite_name)
        for tool in suite.tools:
            schema = tool.parameters.model_json_schema()
            entry = tools.setdefault(
                tool.name,
                {
                    "tool": tool.name,
                    "suites": [],
                    "params": ",".join(schema.get("properties", {})),
                    "required": ",".join(schema.get("required", [])),
                    "description": " ".join(tool.description.split()),
                    "schema": json.dumps(schema, sort_keys=True),
                },
            )
            # A tool shared across suites must have the same signature everywhere, or one class won't fit all.
            if entry["schema"] != json.dumps(schema, sort_keys=True):
                raise ValueError(f"tool {tool.name} has different schemas across suites")
            entry["suites"].append(suite_name)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["tool", "suites", "params", "required", "description", "schema"])
        writer.writeheader()
        for name in sorted(tools):
            row = dict(tools[name])
            row["suites"] = ";".join(row["suites"])
            writer.writerow(row)

    per_suite = {s: sum(s in t["suites"] for t in tools.values()) for s in SUITES}
    print(f"{len(tools)} unique tools -> {args.out}  per suite: {per_suite}")


if __name__ == "__main__":
    main()
