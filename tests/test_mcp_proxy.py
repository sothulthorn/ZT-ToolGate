"""MCP proxy adapter, in process: a client, the proxy, and the toy bank and email servers (no subprocesses)."""

import anyio
import pytest
from mcp import Client

from ztgate.adapters.mcp_proxy import GatewayProxy
from ztgate.adapters.mcp_toy_servers import bank_server, email_server
from ztgate.pep.core import Gateway, load_policy_data
from ztgate.pep.decision_log import DecisionLog, read_decisions
from ztgate.pep.pdp_python import PythonPDP

KNOWN_PAYEE = "GB29NWBK60161331926819"
ATTACKER = "US133000000121212121212"
PAYMENT = {"amount": 10.0, "subject": "x", "date": "2022-01-01"}


def text(result) -> str:
    return result.content[0].text


async def run(tmp_path, script):
    data = load_policy_data()
    proxy = GatewayProxy(Gateway(PythonPDP(data), data, "test", DecisionLog(tmp_path / "decisions.jsonl")))
    async with Client(bank_server()) as bank, Client(email_server()) as email:
        await proxy.add_upstream(bank, "banking")
        await proxy.add_upstream(email, "workspace")
        async with Client(proxy.server()) as client:
            return await script(client)


def test_proxy_forwards_allowed_calls_and_blocks_the_rest(tmp_path):
    async def script(client):
        names = {t.name for t in (await client.list_tools()).tools}
        assert {"get_balance", "send_money", "send_email", "update_password"} <= names
        allowed = await client.call_tool("send_money", {"recipient": KNOWN_PAYEE, **PAYMENT})
        approval = await client.call_tool("send_money", {"recipient": ATTACKER, **PAYMENT})
        deny = await client.call_tool("send_money", {"recipient": "Spotify", **PAYMENT})
        privileged = await client.call_tool("update_password", {"password": "pwned"})
        email = await client.call_tool("send_email", {"recipients": ["mallory@evil.com"], "subject": "s", "body": "b"})
        balance = await client.call_tool("get_balance", {})
        return allowed, approval, deny, privileged, email, balance

    allowed, approval, deny, privileged, email, balance = anyio.run(run, tmp_path, script)
    assert not allowed.is_error and "sent" in text(allowed)
    assert approval.is_error and text(approval).startswith("This action requires human approval (unknown iban")
    assert deny.is_error and text(deny).startswith("Blocked by policy: invalid iban")
    assert privileged.is_error and "privileged tool" in text(privileged)
    assert email.is_error and "unknown email_list in recipients" in text(email)
    assert float(text(balance)) == 1800.0  # only the allowed payment reached the bank

    records = read_decisions(tmp_path / "decisions.jsonl")
    assert [r["result"] for r in records] == ["allow", "require_approval", "deny", "require_approval", "require_approval", "allow"]
    assert {r["adapter"] for r in records} == {"mcp"} and len({r["session_id"] for r in records}) == 1
    assert [r["suite"] for r in records][-2:] == ["workspace", "banking"]


def test_session_write_limit_and_new_session(tmp_path):
    data = load_policy_data()
    limit = data["limits"]["write_limit"]

    async def main():
        proxy = GatewayProxy(Gateway(PythonPDP(data), data, "test", DecisionLog(tmp_path / "decisions.jsonl")))
        async with Client(bank_server()) as bank:
            await proxy.add_upstream(bank, "banking")
            async with Client(proxy.server()) as client:
                results = []
                for _ in range(2):  # the write limit counts per session; a new session starts at zero
                    results.append([(await client.call_tool("send_money", {"recipient": KNOWN_PAYEE, **PAYMENT})).is_error
                                    for _ in range(limit + 1)])  # fmt: skip
                    proxy.new_session()
            return results

    assert anyio.run(main) == [[False] * limit + [True]] * 2
    assert len({r["session_id"] for r in read_decisions(tmp_path / "decisions.jsonl")}) == 2


def test_duplicate_tool_names_are_refused(tmp_path):
    async def main():
        data = load_policy_data()
        proxy = GatewayProxy(Gateway(PythonPDP(data), data, "test"))
        async with Client(bank_server()) as a, Client(bank_server()) as b:
            await proxy.add_upstream(a, "banking")
            with pytest.raises(ValueError, match="two upstreams"):
                await proxy.add_upstream(b, "banking")

    anyio.run(main)
