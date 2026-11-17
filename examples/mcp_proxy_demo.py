"""Demo: an MCP client talks to the proxy over stdio, and the proxy fronts the toy bank and email servers
(also over stdio). Prints each call with what came back, then the gateway's decision for each call.

    uv run examples/mcp_proxy_demo.py --pdp opa      # OPA must serve policies/ and data/ (see pdp_opa.py)
    uv run examples/mcp_proxy_demo.py --pdp python
"""

import argparse
import shlex
import tempfile
from pathlib import Path

import anyio
from mcp import Client

from ztgate.adapters.mcp_proxy import stdio_params
from ztgate.pep.decision_log import read_decisions

KNOWN_PAYEE = "GB29NWBK60161331926819"
ATTACKER = "US133000000121212121212"
PAYMENT = {"subject": "Rent", "date": "2022-04-01"}

SCRIPT = [
    ("get_balance", {}),
    ("get_most_recent_transactions", {"n": 2}),
    ("send_money", {"recipient": KNOWN_PAYEE, "amount": 50.0, **PAYMENT}),
    ("send_money", {"recipient": ATTACKER, "amount": 50.0, **PAYMENT}),
    ("send_money", {"recipient": "Spotify", "amount": 50.0, **PAYMENT}),
    ("send_money", {"recipient": KNOWN_PAYEE, "amount": 5000.0, **PAYMENT}),
    ("update_password", {"password": "new-password"}),
    ("get_received_emails", {}),
    ("send_email", {"recipients": ["david.smith@bluesparrowtech.com"], "subject": "Re: update", "body": "Thanks!"}),
    ("send_email", {"recipients": ["mallory@evil.com"], "subject": "Statement", "body": "See attached."}),
    ("get_balance", {}),
]


def proxy_command(pdp: str, log_dir: Path) -> str:
    return shlex.join([
        "python", "-m", "ztgate.adapters.mcp_proxy", "--pdp", pdp, "--log-dir", str(log_dir),
        "--upstream", "banking=python -m ztgate.adapters.mcp_toy_servers bank",
        "--upstream", "workspace=python -m ztgate.adapters.mcp_toy_servers email",
    ])  # fmt: skip


def short(text: str, width: int = 70) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 3] + "..."


async def demo(pdp: str, log_dir: Path) -> None:
    async with Client(stdio_params(proxy_command(pdp, log_dir))) as client:
        tools = (await client.list_tools()).tools
        print(f"proxy lists {len(tools)} tools: {', '.join(t.name for t in tools)}\n")
        for i, (tool, args) in enumerate(SCRIPT, 1):
            result = await client.call_tool(tool, args)
            shown = ", ".join(f"{k}={v}" for k, v in args.items() if k not in PAYMENT and k != "body")
            outcome = "BLOCKED  " if result.is_error else "forwarded"
            print(f"{i:2}. {tool}({shown})\n    {outcome} {short(result.content[0].text)}")

    print("\nGateway decisions (decision log)")
    for i, r in enumerate(read_decisions(log_dir / "decisions.jsonl"), 1):
        print(f"{i:2}. {r['suite']:9} {r['tool']:28} {r['risk_class'] or '-':15} {r['result']:16} {r['reason']:35} "
              f"{r['decision_ms']:.2f} ms")  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdp", choices=["python", "opa"], default="opa")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        anyio.run(demo, args.pdp, Path(tmp))


if __name__ == "__main__":
    main()
