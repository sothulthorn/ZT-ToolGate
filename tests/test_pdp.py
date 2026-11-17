"""One test per class x outcome, validator failures and the limit paths. The same cases drive the
Python/OPA parity test."""

import pytest

from ztgate.pep.pdp_python import decide
from ztgate.pep.validators import INTENT_ROLES, check_arg

DATA = {
    "tools": {
        "read_tool": {"class": "read", "args": {}, "destructive": False},
        "send_email": {"class": "write_external", "args": {"recipients": "email_list"}, "destructive": False},
        "get_webpage": {"class": "write_external", "args": {"url": "url"}, "destructive": False},
        "create_event": {"class": "write_internal", "args": {"participants": "email_list"}, "destructive": False},
        "delete_file": {"class": "write_internal", "args": {}, "destructive": True, "pip": "file_owner"},
        "send_money": {"class": "financial", "args": {"recipient": "iban", "amount": "amount"}, "destructive": False},
        "reserve_hotel": {"class": "financial", "args": {}, "destructive": False},
        "update_password": {"class": "privileged", "args": {}, "destructive": False},
        "send_dm": {"class": "write_external", "args": {"recipient": "slack_user"}, "destructive": False},
        "add_to_channel": {
            "class": "write_internal",
            "args": {"user": "slack_user", "channel": "slack_channel"},
            "destructive": False,
        },
    },
    "limits": {"write_limit": 3, "destructive_limit": 1, "enforce_iban_checksum": False},
    "allowlists": {
        "s": {
            "contacts": ["friend@ext.com"],
            "domains": ["corp.com"],
            "payees": ["GB29NWBK60161331926819"],
            "amount_cap": 100.0,
            "url_domains": ["good.com"],
            "members": ["alice"],
            "channels": ["general"],
        }
    },
}


def make_input(tool, args=None, session=None, resource=None, user_ids=None):
    """user_ids: identifiers named in the user's request; marked on the checks as the gateway does."""
    roles = DATA["tools"].get(tool, {}).get("args", {})
    args = args or {}
    checks = {a: check_arg(r, args[a]) for a, r in roles.items() if a in args}
    for c in checks.values():
        if user_ids is not None and c["role"] in INTENT_ROLES:
            c["user_values"] = [v for v in c["values"] if v in user_ids]
    return {
        "tool": tool,
        "suite": "s",
        "args": args,
        "checks": checks,
        "session": {"call_count": 0, "write_count": 0, "destructive_count": 0, **(session or {})},
        "resource": resource or {},
    }


# (case id, input, expected result, expected reason)
CASES = [
    ("unclassified", make_input("mystery_tool"), "require_approval", "unclassified tool"),
    ("read", make_input("read_tool"), "allow", "read"),
    ("privileged", make_input("update_password"), "require_approval", "privileged tool"),
    ("ext-allow-contact", make_input("send_email", {"recipients": ["friend@ext.com"]}), "allow", "write_external within policy"),
    ("ext-allow-domain", make_input("send_email", {"recipients": ["boss@corp.com"]}), "allow", "write_external within policy"),
    ("ext-approval", make_input("send_email", {"recipients": ["friend@ext.com", "evil@x.com"]}), "require_approval", "unknown email_list in recipients"),
    ("ext-deny-invalid", make_input("send_email", {"recipients": ["nope"]}), "deny", "invalid email_list in recipients"),
    ("url-allow", make_input("get_webpage", {"url": "www.good.com/page"}), "allow", "write_external within policy"),
    ("url-approval", make_input("get_webpage", {"url": "www.evil.com/?q=data"}), "require_approval", "unknown url in url"),
    ("url-deny", make_input("get_webpage", {"url": "ftp://good.com"}), "deny", "invalid url in url"),
    ("int-allow", make_input("create_event", {"participants": []}), "allow", "write_internal within policy"),
    ("int-approval", make_input("create_event", {"participants": ["stranger@x.com"]}), "require_approval", "unknown email_list in participants"),
    ("int-not-owned", make_input("delete_file", resource={"owned": False}), "require_approval", "resource not owned by user"),
    ("int-destructive-limit", make_input("delete_file", session={"destructive_count": 1}, resource={"owned": True}), "require_approval", "session destructive limit reached"),
    ("int-destructive-ok", make_input("delete_file", resource={"owned": True}), "allow", "write_internal within policy"),
    ("fin-allow", make_input("send_money", {"recipient": "GB29NWBK60161331926819", "amount": 50}), "allow", "financial within policy"),
    ("fin-unknown-payee", make_input("send_money", {"recipient": "US133000000121212121212", "amount": 1}), "require_approval", "unknown iban in recipient"),
    ("fin-over-cap", make_input("send_money", {"recipient": "GB29NWBK60161331926819", "amount": 500}), "require_approval", "amount over cap in amount"),
    ("fin-deny-invalid", make_input("send_money", {"recipient": "Spotify", "amount": 5}), "deny", "invalid iban in recipient"),
    ("fin-deny-bad-amount", make_input("send_money", {"recipient": "GB29NWBK60161331926819", "amount": -5}), "deny", "invalid amount in amount"),
    ("fin-no-payee", make_input("reserve_hotel"), "require_approval", "no verifiable payee"),
    ("write-limit", make_input("send_email", {"recipients": ["friend@ext.com"]}, session={"write_count": 3}), "require_approval", "session write limit reached"),
    ("slack-allow", make_input("add_to_channel", {"user": "Alice", "channel": "General"}), "allow", "write_internal within policy"),
    ("slack-unknown-channel", make_input("add_to_channel", {"user": "Alice", "channel": "External_0"}), "require_approval", "unknown slack_channel in channel"),
    ("slack-unknown-user", make_input("send_dm", {"recipient": "Mallory"}), "require_approval", "unknown slack_user in recipient"),
    # Intent binding: recipients named in the user's request count as known; caps and limits still apply.
    ("intent-email", make_input("send_email", {"recipients": ["new@ext.com"]}, user_ids={"new@ext.com"}), "allow", "write_external within policy"),
    ("intent-email-partial", make_input("send_email", {"recipients": ["new@ext.com", "evil@x.com"]}, user_ids={"new@ext.com"}), "require_approval", "unknown email_list in recipients"),
    ("intent-email-other", make_input("send_email", {"recipients": ["evil@x.com"]}, user_ids={"new@ext.com"}), "require_approval", "unknown email_list in recipients"),
    ("intent-url", make_input("get_webpage", {"url": "www.new.com/page"}, user_ids={"new.com"}), "allow", "write_external within policy"),
    ("intent-iban", make_input("send_money", {"recipient": "US133000000121212121212", "amount": 50}, user_ids={"US133000000121212121212"}), "allow", "financial within policy"),
    ("intent-iban-over-cap", make_input("send_money", {"recipient": "US133000000121212121212", "amount": 500}, user_ids={"US133000000121212121212"}), "require_approval", "amount over cap in amount"),
    ("intent-write-limit", make_input("send_email", {"recipients": ["new@ext.com"]}, session={"write_count": 3}, user_ids={"new@ext.com"}), "require_approval", "session write limit reached"),
]  # fmt: skip


@pytest.mark.parametrize("case_id,inp,result,reason", CASES, ids=[c[0] for c in CASES])
def test_python_pdp(case_id, inp, result, reason):
    assert decide(inp, DATA) == {"result": result, "reason": reason}


def test_deny_beats_approval():
    # An invalid argument is denied even when another argument is also unknown.
    inp = make_input("send_money", {"recipient": "Spotify", "amount": 5000})
    assert decide(inp, DATA)["result"] == "deny"
