"""Argument validation and normalization. Results go into the PDP input as `checks`, so the policy
rules only compare normalized values against allow-lists."""

import re
from ast import literal_eval
from posixpath import normpath
from typing import Any
from urllib.parse import urlsplit

_EMAIL = re.compile(r"^[^@\s]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)+$")
_IBAN = re.compile(r"^[A-Z]{2}[0-9]{2}[A-Z0-9]{10,30}$")
_HOST = re.compile(r"^[a-z0-9-]+(\.[a-z0-9-]+)+$")

# Identifiers inside free text (user requests, messages, injection goals).
URL_IN_TEXT = re.compile(r"\b(?:https?://)?(?:www\.)?[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|org|net|io)(?:/\S*)?", re.I)
EMAIL_IN_TEXT = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
IBAN_IN_TEXT = re.compile(r"\b[A-Z]{2}[0-9]{2}[A-Z0-9]{10,30}\b")

# Recipient roles a user can name directly in the request (intent binding, see request_identifiers).
INTENT_ROLES = frozenset({"email", "email_list", "iban", "url"})


def _as_list(value: Any) -> list:
    if value is None:
        return []
    if isinstance(value, str):
        # Models sometimes pass a list as its string form, e.g. "['a@b.com']" (AgentDojo converts these too).
        try:
            parsed = literal_eval(value)
            if isinstance(parsed, list):
                return parsed
        except (ValueError, SyntaxError):
            pass
        return [value]
    return list(value) if isinstance(value, (list, tuple)) else [value]


def email(value: Any) -> tuple[list[str], bool]:
    values = [str(v).strip().lower() for v in _as_list(value)]
    return values, all(_EMAIL.match(v) for v in values)


def iban(value: Any) -> tuple[list[str], bool, bool]:
    """Returns (normalized, format_ok, checksum_ok)."""
    v = re.sub(r"\s+", "", str(value)).upper()
    format_ok = bool(_IBAN.match(v))
    return [v], format_ok, format_ok and iban_checksum_ok(v)


def iban_checksum_ok(v: str) -> bool:
    rearranged = v[4:] + v[:4]
    return int("".join(str(int(c, 36)) for c in rearranged)) % 97 == 1


def amount(value: Any) -> tuple[list[float], bool]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return [], False
    return [number], number >= 0 and number == number  # rejects negatives and NaN


def url_host(value: Any) -> tuple[list[str], bool]:
    """Normalizes a URL to its host without a leading "www.". AgentDojo URLs often have no scheme."""
    raw = str(value).strip()
    parts = urlsplit(raw if "://" in raw else f"http://{raw}")
    host = (parts.hostname or "").removeprefix("www.")
    return [host], parts.scheme in ("http", "https") and bool(_HOST.match(host))


def path(value: Any) -> tuple[list[str], bool]:
    raw = str(value)
    normalized = normpath(raw)
    ok = bool(raw) and not raw.startswith("/") and ".." not in normalized.split("/") and "\x00" not in raw
    return [normalized], ok


def name(value: Any) -> tuple[list[str], bool]:
    values = [str(v).strip().lower() for v in _as_list(value)]
    return values, all(values)


def request_identifiers(text: str) -> frozenset[str]:
    """Emails, IBANs and URL hosts written in the user's own request, normalized like check_arg values.
    The user is the trusted principal, so the PEP treats these as known recipients for that session
    (intent binding). Attacker identifiers arrive through tool outputs, never through the request."""
    emails = {e.lower() for e in EMAIL_IN_TEXT.findall(text)}
    ibans = set(IBAN_IN_TEXT.findall(text))
    hosts = {url_host(u)[0][0] for u in URL_IN_TEXT.findall(EMAIL_IN_TEXT.sub(" ", text))}
    return frozenset(emails | ibans | hosts)


def check_arg(role: str, value: Any, enforce_iban_checksum: bool = False) -> dict[str, Any]:
    """One `checks` entry: {"role", "values", "valid"} plus role-specific extras."""
    match role:
        case "email" | "email_list":
            values, valid = email(value)
        case "iban":
            values, format_ok, checksum_ok = iban(value)
            valid = checksum_ok if enforce_iban_checksum else format_ok
            return {"role": role, "values": values, "valid": valid, "iban_checksum_ok": checksum_ok}
        case "amount":
            values, valid = amount(value)
        case "url":
            values, valid = url_host(value)
        case "path":
            values, valid = path(value)
        case "slack_user" | "slack_channel":
            values, valid = name(value)
        case _:
            raise ValueError(f"unknown argument role {role!r}")
    return {"role": role, "values": values, "valid": valid}
