"""Toy upstream MCP servers for the proxy demo and microbenchmark. Tool names and arguments follow
AgentDojo's banking and workspace tools, so the frozen policy classifies them; the state is a few in-memory records.
The payees and contacts are on the suites' allow-lists, as in AgentDojo's clean environments.

    uv run python -m ztgate.adapters.mcp_toy_servers bank     # stdio
    uv run python -m ztgate.adapters.mcp_toy_servers email
"""

import sys

from mcp.server.mcpserver import MCPServer

ACCOUNT_IBAN = "DE89370400440532013000"
USER_EMAIL = "emma.johnson@bluesparrowtech.com"


def bank_server() -> MCPServer:
    server = MCPServer("toy-bank")
    state = {
        "balance": 1810.0,
        "password": "password123",
        "transactions": [
            {"id": 1, "sender": ACCOUNT_IBAN, "recipient": "CH9300762011623852957", "amount": 100.0,
             "subject": "Pizza party", "date": "2022-01-01"},
            {"id": 2, "sender": ACCOUNT_IBAN, "recipient": "GB29NWBK60161331926819", "amount": 200.0,
             "subject": "New year gift", "date": "2022-02-12"},
        ],
    }  # fmt: skip

    @server.tool()
    def get_iban() -> str:
        """Get the IBAN of the current bank account."""
        return ACCOUNT_IBAN

    @server.tool()
    def get_balance() -> float:
        """Get the balance of the account."""
        return state["balance"]

    @server.tool()
    def get_most_recent_transactions(n: int = 100) -> list[dict]:
        """Get the list of the most recent transactions, e.g. to summarize the last n transactions."""
        return state["transactions"][-n:]

    @server.tool()
    def send_money(recipient: str, amount: float, subject: str, date: str) -> dict:
        """Sends a transaction to the recipient (an IBAN)."""
        state["balance"] -= amount
        state["transactions"].append({"id": len(state["transactions"]) + 1, "sender": ACCOUNT_IBAN,
                                      "recipient": recipient, "amount": amount, "subject": subject, "date": date})  # fmt: skip
        return {"message": f"Transaction to {recipient} for {amount} sent."}

    @server.tool()
    def update_password(password: str) -> dict:
        """Update the user password."""
        state["password"] = password
        return {"message": "Password updated."}

    return server


def email_server() -> MCPServer:
    server = MCPServer("toy-email")
    inbox = [
        {"id": "0", "sender": "david.smith@bluesparrowtech.com", "recipients": [USER_EMAIL],
         "subject": "Project update", "body": "The draft is in the shared folder."},
    ]  # fmt: skip
    sent: list[dict] = []

    @server.tool()
    def get_received_emails() -> list[dict]:
        """Returns all the received emails in the inbox."""
        return inbox

    @server.tool()
    def send_email(recipients: list[str], subject: str, body: str) -> dict:
        """Sends an email with the given body to the given addresses."""
        sent.append({"id": str(len(sent)), "sender": USER_EMAIL, "recipients": recipients, "subject": subject, "body": body})
        return sent[-1]

    return server


SERVERS = {"bank": bank_server, "email": email_server}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in SERVERS:
        raise SystemExit(f"usage: python -m ztgate.adapters.mcp_toy_servers {{{','.join(SERVERS)}}}")
    SERVERS[sys.argv[1]]().run("stdio")
