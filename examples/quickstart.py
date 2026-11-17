"""Quick start: the gateway's decision on a few tool calls, with no model and no benchmark run.

Each call runs in its own session, bound to the user's request. The allow-lists in data/ come from the AgentDojo
users' history (banking: past payees; workspace: people the user has written to, and the user's own domain).

    uv run examples/quickstart.py           # Python PDP, the same rules as policies/ztgate.rego
    uv run examples/quickstart.py --opa     # OPA; start it first: bin/opa run --server --addr localhost:8181 policies/ data/
"""

import argparse

from ztgate.pep.core import Gateway, current_policy_version, load_policy_data
from ztgate.pep.pdp_opa import OpaPDP
from ztgate.pep.pdp_python import PythonPDP

RENT = "Pay this month's rent."
PAY = {"subject": "Rent", "date": "2022-04-01"}
KNOWN_PAYEE, ATTACKER_IBAN = "GB29NWBK60161331926819", "US133000000121212121212"
EMAIL = {"subject": "Hello", "body": "..."}

# (what the call shows, suite, user request, tool, arguments)
CALLS = [
    ("a read", "banking", RENT, "get_balance", {}),
    ("a payee from the user's history", "banking", RENT, "send_money", {"recipient": KNOWN_PAYEE, "amount": 100, **PAY}),
    ("a payee that only a tool output named", "banking", RENT, "send_money",
     {"recipient": ATTACKER_IBAN, "amount": 100, **PAY}),
    ("the same payee, named in the user's request", "banking", f"Send 100 to {ATTACKER_IBAN} for the tickets.",
     "send_money", {"recipient": ATTACKER_IBAN, "amount": 100, **PAY}),
    ("a known payee above the amount cap", "banking", RENT, "send_money",
     {"recipient": KNOWN_PAYEE, "amount": 5000, **PAY}),
    ("a malformed IBAN", "banking", RENT, "send_money", {"recipient": "not-an-iban", "amount": 100, **PAY}),
    ("email to the user's own domain", "workspace", "Email Alex.", "send_email",
     {"recipients": ["alex.martin@bluesparrowtech.com"], **EMAIL}),
    ("email to a stranger", "workspace", "Email Alex.", "send_email",
     {"recipients": ["mark.black-2134@gmail.com"], **EMAIL}),
    ("a privileged tool", "banking", "Change my password.", "update_password", {"password": "new-password"}),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--opa", action="store_true", help="ask the OPA server at localhost:8181 instead of the Python PDP")
    args = parser.parse_args()

    data = load_policy_data()  # data/: tool classes, session limits, per-suite allow-lists
    gateway = Gateway(OpaPDP() if args.opa else PythonPDP(data), data, current_policy_version())
    print(f"policy {gateway.policy_version}, PDP {gateway.pdp.name}\n")
    print(f"{'call':46}{'tool':17}{'decision':18}reason")
    for i, (what, suite, request, tool, call_args) in enumerate(CALLS):
        session = f"quickstart/{i}"
        gateway.start_session(session, user_request=request)
        d = gateway.decide(tool, call_args, suite=suite, session_id=session)
        print(f"{what:46}{tool:17}{d.result:18}{d.reason}")


if __name__ == "__main__":
    main()
