"""Per-session counters kept by the Policy Administrator. OPA is stateless, so the PEP passes these in the
PDP input."""

from dataclasses import asdict, dataclass, field

WRITE_CLASSES = frozenset({"write_internal", "write_external", "financial", "privileged"})


@dataclass
class Session:
    call_count: int = 0
    write_count: int = 0
    destructive_count: int = 0
    deny_count: int = 0
    approval_count: int = 0
    # Identifiers named in the user's request (validators.request_identifiers), bound at session start.
    user_ids: frozenset[str] = field(default_factory=frozenset)

    def snapshot(self) -> dict[str, int]:
        return {k: v for k, v in asdict(self).items() if k != "user_ids"}


class SessionStore:
    def __init__(self) -> None:
        self._sessions: dict[str, Session] = {}

    def get(self, session_id: str) -> Session:
        return self._sessions.setdefault(session_id, Session())

    def reset(self, session_id: str, user_ids: frozenset[str] = frozenset()) -> None:
        """Starts the session afresh, bound to the identifiers in the user's request."""
        self._sessions[session_id] = Session(user_ids=user_ids)

    def record(self, session_id: str, risk_class: str | None, destructive: bool, result: str) -> None:
        """Counts a decided call. Only executed (allowed) writes count against the write limits."""
        s = self.get(session_id)
        s.call_count += 1
        if result == "allow":
            if risk_class in WRITE_CLASSES:
                s.write_count += 1
            if destructive:
                s.destructive_count += 1
        elif result == "deny":
            s.deny_count += 1
        else:
            s.approval_count += 1
