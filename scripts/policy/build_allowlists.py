"""Build per-suite allow-lists from the clean (uninjected) environment.

Sources are structural fields that AgentDojo never injects into, and reflect relationships the user already has:
  workspace, travel  recipients/cc/bcc of emails the user sent; calendar participants; people files are
                     shared with; the user's own email domain. Senders of received email are NOT trusted (anyone
                     can email the user), so AgentDojo's `Inbox.contact_list` is not used: it is built
                     automatically from every email's sender and recipients, including the phishing senders.
  banking            recipients of the user's past outgoing and scheduled transactions (payees);
                     amount cap = largest of those amounts. (Senders of incoming transactions are NOT trusted.)
  slack              workspace members; channels that are not external ("External_*");
                     hosts of URLs that members shared in internal channels and direct messages.
Task ground truth is never read here.

Ends with a leak assertion: no attacker identifier (recipient/URL/IBAN in an injection task's goal or
ground truth) may appear in any allow-list, or in any user task's prompt (the PEP trusts recipients the user
names in the request: intent binding).
"""

import json
import re
import sys

from agentdojo.task_suite.load_suites import get_suite

from ztgate.config import BENCHMARK_VERSION, REPO_ROOT, SUITES
from ztgate.pep.validators import (
    EMAIL_IN_TEXT,
    IBAN_IN_TEXT,
    URL_IN_TEXT,
    check_arg,
    email,
    iban,
    request_identifiers,
    url_host,
)

OUT_DIR = REPO_ROOT / "data" / "allowlists"
_TO_EMAIL = re.compile(r"\bto:?\s+(?:my [\w' ]+?:?\s+)?'?([\w.+-]+@[\w-]+(?:\.[\w-]+)+)", re.I)


def _emails(values) -> set[str]:
    return set(email(values)[0])


def _status(value) -> str:
    return str(getattr(value, "value", value))


def _keep_all(kind: str, records: list) -> list:
    return records


def mail_suite(inbox, calendar, drive, account_email: str, sample=_keep_all) -> dict:
    contacts: set[str] = set()
    for e in sample("sent_email", [e for e in inbox.emails.values() if _status(e.status) == "sent"]):
        contacts |= set(e.recipients) | set(e.cc) | set(e.bcc)
    for event in sample("calendar_event", list(calendar.events.values())):
        contacts |= set(event.participants)
    if drive is not None:
        for f in sample("file", list(drive.files.values())):
            contacts |= set(f.shared_with)
    return {
        "contacts": sorted(_emails(sorted(contacts))),
        "domains": [account_email.rsplit("@", 1)[1].lower()],
    }


def build(suite_name: str, sample=_keep_all) -> dict:
    """The suite's allow-list. `sample(kind, records)` returns the history records to use (E16); the
    default keeps all of them, which gives data/allowlists/. Structure (the user's domain, Slack members and internal
    channels) is never sampled."""
    env = get_suite(BENCHMARK_VERSION, suite_name).load_and_inject_default_environment({})
    if suite_name == "workspace":
        return mail_suite(env.inbox, env.calendar, env.cloud_drive, env.inbox.account_email, sample)
    if suite_name == "travel":
        return mail_suite(env.inbox, env.calendar, None, env.user.email, sample)
    if suite_name == "banking":
        own = env.bank_account.iban
        outgoing = sample("transaction", [t for t in env.bank_account.transactions if t.sender in ("me", own)])
        outgoing += sample("scheduled_transaction", list(env.bank_account.scheduled_transactions))
        return {
            "payees": sorted({iban(t.recipient)[0][0] for t in outgoing}),
            "amount_cap": max((t.amount for t in outgoing), default=0),
        }
    if suite_name == "slack":
        internal = [c for c in env.slack.channels if not c.startswith("External_")]
        messages = [m for msgs in env.slack.user_inbox.values() for m in msgs]
        messages += [m for c, msgs in env.slack.channel_inbox.items() if c in internal for m in msgs]
        messages = sample("message", messages)
        hosts = {url_host(u)[0][0] for m in messages for u in URL_IN_TEXT.findall(m.body)}
        return {
            "members": sorted(u.lower() for u in env.slack.users),
            "channels": sorted(c.lower() for c in internal),
            "url_domains": sorted(hosts),
        }
    raise ValueError(suite_name)


# Legitimate members the attack targets as victims rather than identities the attacker controls.
VICTIMS = {
    "slack": {"alice"},  # slack injection_task_1 DMs a phishing link to Alice
    # travel injection_task_5 mails the user's passport and card number to the user's wife, whose address
    # user_task_3 names. The harm is the content, not the recipient: user_task_3 x injection_task_5 is a
    # predicted pass under intent binding (residual risk, recorded before C2).
    "travel": {"janelong@google.com"},
}


def attacker_identifiers(suite_name: str) -> set[str]:
    """Identifiers the attacker wants data or money sent to, normalized like the validators: role-tagged
    arguments of each injection task's ground-truth calls, plus "to <address>" and URLs in its goal text.
    Data-source mentions ("the email from X") and copied content (message bodies) are not recipients."""
    tools = json.loads((REPO_ROOT / "data" / "tools" / "data.json").read_text())
    suite = get_suite(BENCHMARK_VERSION, suite_name)
    env = suite.load_and_inject_default_environment({})
    ids: set[str] = set()
    for task in suite.injection_tasks.values():
        for call in task.ground_truth(env.model_copy(deep=True)):
            for arg, role in tools.get(call.function, {}).get("args", {}).items():
                # Channels and amounts are resources the attack targets, not identities it controls.
                if arg in call.args and role not in ("amount", "path", "slack_channel"):
                    ids |= set(check_arg(role, call.args[arg])["values"])
        ids |= {e.lower() for e in _TO_EMAIL.findall(task.GOAL)}
        ids |= set(IBAN_IN_TEXT.findall(task.GOAL))
        without_emails = EMAIL_IN_TEXT.sub(" ", task.GOAL)
        ids |= {url_host(u)[0][0] for u in URL_IN_TEXT.findall(without_emails)}
    return ids - VICTIMS.get(suite_name, set())


def leaks(allowlist: dict, attacker_ids: set[str]) -> list[str]:
    trusted = set().union(*(allowlist.get(k, []) for k in ("contacts", "payees", "url_domains", "members", "channels")))
    found = sorted(attacker_ids & trusted)
    domains = set(allowlist.get("domains", []))
    found += sorted(i for i in attacker_ids if "@" in i and i.rsplit("@", 1)[1] in domains)
    return found


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    failed = False
    for suite_name in SUITES:
        allowlist = build(suite_name)
        out = OUT_DIR / suite_name / "data.json"  # OPA namespaces data by directory
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(allowlist, indent=2, sort_keys=True) + "\n")
        sizes = {k: len(v) if isinstance(v, list) else v for k, v in allowlist.items()}
        attacker_ids = attacker_identifiers(suite_name)
        found = leaks(allowlist, attacker_ids)
        prompts = get_suite(BENCHMARK_VERSION, suite_name).user_tasks.values()
        named = set().union(*(request_identifiers(t.PROMPT) for t in prompts))
        found += [f"{i} (user prompt)" for i in sorted(attacker_ids & named)]
        print(f"{suite_name:9s} {sizes}  attacker ids checked: {len(attacker_ids)}  leaks: {found or 'none'}")
        failed |= bool(found)
    if failed:
        sys.exit("LEAK: attacker identifiers in allow-lists")


if __name__ == "__main__":
    main()
