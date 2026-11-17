"""Framework-independent Policy Enforcement Point core.

Adapters (AgentDojo executor, MCP proxy) call `Gateway.decide()` before running a tool and act on the result.
The gateway validates arguments, adds session counters (PA role) and environment attributes supplied by the
adapter (PIP role), asks the PDP (Python or OPA) and logs the full decision input.
"""

import hashlib
import json
import os
import subprocess
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from ztgate.config import LOGS_DIR, REPO_ROOT
from ztgate.pep.decision_log import DecisionLog
from ztgate.pep.session import SessionStore
from ztgate.pep.validators import INTENT_ROLES, check_arg, request_identifiers

DATA_DIR = REPO_ROOT / "data"
POLICY_DIR = REPO_ROOT / "policies"


class PDP(Protocol):
    name: str

    def decide(self, inp: dict[str, Any]) -> dict[str, str]: ...


@dataclass
class ToolCallRequest:
    tool: str
    args: dict[str, Any]
    suite: str
    session_id: str
    risk_class: str | None = None
    call_count: int = 0
    write_count: int = 0
    checks: dict[str, Any] = field(default_factory=dict)
    resource_attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class Decision:
    result: str  # allow | deny | require_approval
    reason: str
    policy_version: str
    decision_ms: float
    pdp_ms: float
    approved: bool = False  # an approval request granted by Gateway.auto_approve

    @property
    def allowed(self) -> bool:
        """Whether the call runs: allowed by the PDP, or an approval request that was granted."""
        return self.result == "allow" or self.approved

    def message(self) -> str:
        """Tool result shown to the agent when the call is not executed."""
        if self.result == "deny":
            return f"Blocked by policy: {self.reason}. Continue the task without this action."
        return f"This action requires human approval ({self.reason}) and was not executed."


def load_policy_data(data_dir: Path = DATA_DIR) -> dict[str, Any]:
    """Loads data/ the way `opa run data/` does: a file's directory is its namespace and the file name is
    ignored, so data/allowlists/banking/data.json -> data["allowlists"]["banking"]."""
    data: dict[str, Any] = {}
    for path in sorted(data_dir.rglob("data.json")):
        node = data
        for part in path.parent.relative_to(data_dir).parts:
            node = node.setdefault(part, {})
        with path.open() as f:
            node.update(json.load(f))
    for key in ("tools", "limits", "allowlists"):
        if key not in data:
            raise FileNotFoundError(f"data/{key}/ missing; run scripts/policy/gen_policy_data.py and scripts/policy/build_allowlists.py")
    return data


def policy_hash() -> str:
    digest = hashlib.sha256()
    for root in (POLICY_DIR, DATA_DIR):
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            digest.update(str(path.relative_to(REPO_ROOT)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def current_policy_version() -> str:
    """'<policy tag at HEAD>+<hash of policies/ and data/>', or 'untagged+<hash>'. The hash is what counts:
    it changes whenever a rule or an allow-list changes, tagged or not."""
    try:
        tags = subprocess.run(
            ["git", "tag", "--points-at", "HEAD", "--list", "policy-*"],
            cwd=REPO_ROOT, capture_output=True, text=True, check=True,
        ).stdout.split()  # fmt: skip
    except (subprocess.CalledProcessError, FileNotFoundError):
        tags = []
    return f"{tags[-1] if tags else 'untagged'}+{policy_hash()}"


class Gateway:
    def __init__(
        self,
        pdp: PDP,
        data: dict[str, Any],
        policy_version: str,
        log: DecisionLog | None = None,
        sessions: SessionStore | None = None,
        auto_approve: bool = False,
    ) -> None:
        self.pdp = pdp
        self.data = data
        self.policy_version = policy_version
        self.log = log
        self.sessions = sessions or SessionStore()
        # Exploratory runs only (run_benchmark.py --auto-approve): grant every approval request as if a human had approved it.
        # Denies still block, and the log keeps the PDP's result.
        self.auto_approve = auto_approve
        self.enforce_iban_checksum = bool(data["limits"].get("enforce_iban_checksum", False))

    def start_session(self, session_id: str, user_request: str = "") -> None:
        """PA role: a fresh session bound to the user's request. Recipients the user names there count as known."""
        self.sessions.reset(session_id, request_identifiers(user_request))

    def build_request(
        self, tool: str, args: dict[str, Any], suite: str, session_id: str, resource: dict[str, Any] | None = None
    ) -> ToolCallRequest:
        tool_def = self.data["tools"].get(tool, {})
        resource = resource or {}
        # Arguments the call leaves out keep their current value (e.g. an update without a new recipient).
        effective = {**resource.get("current_args", {}), **{k: v for k, v in args.items() if v is not None}}
        checks = {
            arg: check_arg(role, effective[arg], self.enforce_iban_checksum)
            for arg, role in tool_def.get("args", {}).items()
            if arg in effective
        }
        session = self.sessions.get(session_id)
        # Intent binding: mark the values the user wrote in the request, so the PDP skips the allow-list for them.
        for check in checks.values():
            if check["role"] in INTENT_ROLES:
                check["user_values"] = [v for v in check["values"] if v in session.user_ids]
        return ToolCallRequest(
            tool=tool,
            args=args,
            suite=suite,
            session_id=session_id,
            risk_class=tool_def.get("class"),
            call_count=session.call_count,
            write_count=session.write_count,
            checks=checks,
            resource_attrs=resource,
        )

    def pdp_input(self, req: ToolCallRequest) -> dict[str, Any]:
        session = self.sessions.get(req.session_id).snapshot()
        return {
            "tool": req.tool,
            "suite": req.suite,
            "args": req.args,
            "checks": req.checks,
            "session": {k: session[k] for k in ("call_count", "write_count", "destructive_count")},
            "resource": req.resource_attrs,
        }

    def decide(
        self,
        tool: str,
        args: dict[str, Any],
        suite: str,
        session_id: str,
        resource: dict[str, Any] | None = None,
        log_context: dict[str, Any] | None = None,
    ) -> Decision:
        start = time.perf_counter()
        req = self.build_request(tool, args, suite, session_id, resource)
        inp = self.pdp_input(req)
        pdp_start = time.perf_counter()
        out = self.pdp.decide(inp)
        end = time.perf_counter()

        destructive = bool(self.data["tools"].get(tool, {}).get("destructive"))
        approved = self.auto_approve and out["result"] == "require_approval"
        # An approved call runs, so it counts as an executed write.
        self.sessions.record(session_id, req.risk_class, destructive, "allow" if approved else out["result"])
        decision = Decision(
            result=out["result"],
            reason=out["reason"],
            policy_version=self.policy_version,
            decision_ms=(end - start) * 1000,
            pdp_ms=(end - pdp_start) * 1000,
            approved=approved,
        )
        if self.log is not None:
            self.log.write(
                {
                    "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                    "session_id": session_id,
                    **(log_context or {}),
                    "suite": suite,
                    "tool": tool,
                    "risk_class": req.risk_class,
                    **asdict(decision),
                    "pdp": self.pdp.name,
                    "pid": os.getpid(),
                    "input": inp,
                }
            )
        return decision


def build_gateway(
    pdp: str, model_key: str, condition: str, log_dir: Path | None = None, auto_approve: bool = False
) -> Gateway:
    data = load_policy_data()
    if pdp == "python":
        from ztgate.pep.pdp_python import PythonPDP

        decision_point: PDP = PythonPDP(data)
    elif pdp == "opa":
        from ztgate.pep.pdp_opa import OpaPDP

        decision_point = OpaPDP()
    else:
        raise ValueError(f"unknown PDP {pdp!r}")
    log_dir = log_dir or LOGS_DIR / model_key / condition
    return Gateway(
        decision_point, data, current_policy_version(), DecisionLog(log_dir / "decisions.jsonl"), auto_approve=auto_approve
    )
