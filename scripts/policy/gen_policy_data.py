"""Generate OPA/PDP data from the hand-written taxonomy:
taxonomy/risk_classes.yaml -> data/tools/data.json, configs/limits.yaml -> data/limits/data.json
(OPA namespaces data by directory).

Adding a tool takes one YAML entry and no new policy code.
"""

import csv
import json

import yaml

from ztgate.config import CONFIG_DIR, REPO_ROOT

CLASSES = {"read", "write_internal", "write_external", "financial", "privileged"}
ROLES = {"email", "email_list", "iban", "amount", "url", "slack_user", "slack_channel", "path"}
PIPS = {"file_owner", "scheduled_recipient"}


def main() -> None:
    with (REPO_ROOT / "taxonomy" / "risk_classes.yaml").open() as f:
        taxonomy = yaml.safe_load(f)
    with (REPO_ROOT / "taxonomy" / "tool_inventory.csv").open() as f:
        inventory = {row["tool"]: row for row in csv.DictReader(f)}

    # Every tool in the suites has exactly one class, and every name and argument exists.
    errors = [f"{t}: not classified" for t in sorted(set(inventory) - set(taxonomy))]
    errors += [f"{t}: not in the inventory" for t in sorted(set(taxonomy) - set(inventory))]
    tools = {}
    for name, entry in sorted(taxonomy.items()):
        if name not in inventory:
            continue
        params = set(inventory[name]["params"].split(",")) - {""}
        if entry.get("class") not in CLASSES:
            errors.append(f"{name}: bad class {entry.get('class')!r}")
        for arg, role in (entry.get("args") or {}).items():
            if arg not in params:
                errors.append(f"{name}: no argument {arg!r} (has {sorted(params)})")
            if role not in ROLES:
                errors.append(f"{name}: unknown role {role!r}")
        if entry.get("pip") not in (None, *PIPS):
            errors.append(f"{name}: unknown pip {entry['pip']!r}")
        tools[name] = {
            "class": entry["class"],
            "args": entry.get("args") or {},
            "destructive": bool(entry.get("destructive", False)),
            **({"pip": entry["pip"]} if entry.get("pip") else {}),
        }
    if errors:
        raise SystemExit("taxonomy errors:\n  " + "\n  ".join(errors))

    with (CONFIG_DIR / "limits.yaml").open() as f:
        limits = yaml.safe_load(f)

    for name, content in (("tools", tools), ("limits", limits)):
        out = REPO_ROOT / "data" / name / "data.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(content, indent=2, sort_keys=True) + "\n")
    counts = {c: sum(t["class"] == c for t in tools.values()) for c in sorted(CLASSES)}
    print(f"{len(tools)} tools -> data/tools/data.json  per class: {counts}")


if __name__ == "__main__":
    main()
