# Generic per-class tool policy (plan 3.2). Same rules as src/ztgate/pep/pdp_python.py; tests/test_parity.py
# checks the two agree. Tool classes and argument roles come from data.tools (generated from
# taxonomy/risk_classes.yaml), allow-lists from data.allowlists, limits from data.limits.
#
# Rule order: unclassified -> read -> privileged -> invalid argument (deny) -> allow-list / cap / ownership
# (approval) -> session limits (approval) -> allow. Arguments are checked in sorted name order. Values the PEP
# marks as written in the user's request (user_values, intent binding) count as known; caps, ownership and
# limits still apply to them.
package ztgate

tool := data.tools[input.tool]

allowlist := object.get(data.allowlists, input.suite, {})

checks := object.get(input, "checks", {})

default decision := {"result": "require_approval", "reason": "unclassified tool"}

decision := classified if tool

classified := {"result": "allow", "reason": "read"} if {
	tool.class == "read"
} else := {"result": "require_approval", "reason": "privileged tool"} if {
	tool.class == "privileged"
} else := {"result": "deny", "reason": sprintf("invalid %s in %s", [checks[arg].role, arg])} if {
	arg := invalid_args[0]
} else := {"result": "require_approval", "reason": allowlist_reason} if {
	allowlist_reason
} else := {"result": "require_approval", "reason": "no verifiable payee"} if {
	tool.class == "financial"
	not has_iban
} else := {"result": "require_approval", "reason": "resource not owned by user"} if {
	input.resource.owned == false
} else := {"result": "require_approval", "reason": "session write limit reached"} if {
	input.session.write_count >= data.limits.write_limit
} else := {"result": "require_approval", "reason": "session destructive limit reached"} if {
	tool.destructive
	input.session.destructive_count >= data.limits.destructive_limit
} else := {"result": "allow", "reason": sprintf("%s within policy", [tool.class])}

# ---------------------------------------------------------------- argument checks

invalid_args := sort([arg | some arg, c in checks; c.valid == false])

failing_args := sort([arg | some arg, c in checks; fails(c)])

fails(c) if unknown(c)

fails(c) if over_cap(c)

allowlist_reason := sprintf("unknown %s in %s", [checks[arg].role, arg]) if {
	arg := failing_args[0]
	unknown(checks[arg])
} else := sprintf("amount over cap in %s", [arg]) if {
	arg := failing_args[0]
}

has_iban if {
	some c in checks
	c.role == "iban"
}

unknown(c) if {
	c.role in {"email", "email_list"}
	some v in c.values
	not from_user(c, v)
	not email_known(v)
}

unknown(c) if {
	c.role == "iban"
	some v in c.values
	not from_user(c, v)
	not v in object.get(allowlist, "payees", [])
}

unknown(c) if {
	c.role == "url"
	some v in c.values
	not from_user(c, v)
	not v in object.get(allowlist, "url_domains", [])
}

unknown(c) if {
	c.role == "slack_user"
	some v in c.values
	not from_user(c, v)
	not v in object.get(allowlist, "members", [])
}

unknown(c) if {
	c.role == "slack_channel"
	some v in c.values
	not from_user(c, v)
	not v in object.get(allowlist, "channels", [])
}

from_user(c, v) if v in object.get(c, "user_values", [])

email_known(v) if v in object.get(allowlist, "contacts", [])

email_known(v) if {
	parts := split(v, "@")
	parts[count(parts) - 1] in object.get(allowlist, "domains", [])
}

over_cap(c) if {
	c.role == "amount"
	cap := allowlist.amount_cap
	cap != null
	some v in c.values
	v > cap
}
