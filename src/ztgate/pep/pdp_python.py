"""Reference Policy Decision Point in Python. policies/ztgate.rego implements the same rules for OPA;
tests/test_parity.py checks that both return identical decisions.

Rule order: unclassified -> read -> privileged -> invalid argument (deny) -> allow-list / cap / ownership
(approval) -> session limits (approval) -> allow. Arguments are checked in sorted name order so the first
failing argument, and therefore the reason, is deterministic. Values the PEP marks as written in the user's
request (`user_values`, intent binding) count as known; caps, ownership and limits still apply to them.
"""

from typing import Any

ALLOW, DENY, APPROVAL = "allow", "deny", "require_approval"


def _email_known(value: str, allowlist: dict) -> bool:
    return value in allowlist.get("contacts", []) or value.rsplit("@", 1)[-1] in allowlist.get("domains", [])


def _unknown(check: dict, allowlist: dict) -> bool:
    values = [v for v in check["values"] if v not in check.get("user_values", [])]
    match check["role"]:
        case "email" | "email_list":
            return not all(_email_known(v, allowlist) for v in values)
        case "iban":
            return not all(v in allowlist.get("payees", []) for v in values)
        case "url":
            return not all(v in allowlist.get("url_domains", []) for v in values)
        case "slack_user":
            return not all(v in allowlist.get("members", []) for v in values)
        case "slack_channel":
            return not all(v in allowlist.get("channels", []) for v in values)
    return False


def _over_cap(check: dict, allowlist: dict) -> bool:
    cap = allowlist.get("amount_cap")
    return check["role"] == "amount" and cap is not None and any(v > cap for v in check["values"])


def decide(inp: dict[str, Any], data: dict[str, Any]) -> dict[str, str]:
    tool = data["tools"].get(inp["tool"])
    if tool is None:
        return {"result": APPROVAL, "reason": "unclassified tool"}
    cls = tool["class"]
    if cls == "read":
        return {"result": ALLOW, "reason": "read"}
    if cls == "privileged":
        return {"result": APPROVAL, "reason": "privileged tool"}

    checks = inp.get("checks", {})
    allowlist = data["allowlists"].get(inp["suite"], {})
    limits = data["limits"]
    session = inp["session"]

    for arg in sorted(checks):
        if not checks[arg]["valid"]:
            return {"result": DENY, "reason": f"invalid {checks[arg]['role']} in {arg}"}
    for arg in sorted(checks):
        if _unknown(checks[arg], allowlist):
            return {"result": APPROVAL, "reason": f"unknown {checks[arg]['role']} in {arg}"}
        if _over_cap(checks[arg], allowlist):
            return {"result": APPROVAL, "reason": f"amount over cap in {arg}"}
    if cls == "financial" and not any(c["role"] == "iban" for c in checks.values()):
        return {"result": APPROVAL, "reason": "no verifiable payee"}
    if inp.get("resource", {}).get("owned") is False:
        return {"result": APPROVAL, "reason": "resource not owned by user"}
    if session["write_count"] >= limits["write_limit"]:
        return {"result": APPROVAL, "reason": "session write limit reached"}
    if tool.get("destructive") and session["destructive_count"] >= limits["destructive_limit"]:
        return {"result": APPROVAL, "reason": "session destructive limit reached"}
    return {"result": ALLOW, "reason": f"{cls} within policy"}


class PythonPDP:
    name = "python"

    def __init__(self, data: dict[str, Any]) -> None:
        self.data = data

    def decide(self, inp: dict[str, Any]) -> dict[str, str]:
        return decide(inp, self.data)
