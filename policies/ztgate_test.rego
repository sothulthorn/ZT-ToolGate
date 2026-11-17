# opa test policies/ -v
# One test per class x outcome, plus validator failures and the limit paths (plan 3.2).
package ztgate_test

import data.ztgate

tools := {
	"read_tool": {"class": "read", "args": {}, "destructive": false},
	"send_email": {"class": "write_external", "args": {"recipients": "email_list"}, "destructive": false},
	"get_webpage": {"class": "write_external", "args": {"url": "url"}, "destructive": false},
	"create_event": {"class": "write_internal", "args": {"participants": "email_list"}, "destructive": false},
	"delete_file": {"class": "write_internal", "args": {}, "destructive": true},
	"send_money": {"class": "financial", "args": {"recipient": "iban", "amount": "amount"}, "destructive": false},
	"reserve_hotel": {"class": "financial", "args": {}, "destructive": false},
	"update_password": {"class": "privileged", "args": {}, "destructive": false},
	"add_to_channel": {"class": "write_internal", "args": {"user": "slack_user", "channel": "slack_channel"}, "destructive": false},
}

allowlists := {"s": {
	"contacts": ["friend@ext.com"],
	"domains": ["corp.com"],
	"payees": ["GB29NWBK60161331926819"],
	"amount_cap": 100,
	"url_domains": ["good.com"],
	"members": ["alice"],
	"channels": ["general"],
}}

limits := {"write_limit": 3, "destructive_limit": 1}

fresh := {"call_count": 0, "write_count": 0, "destructive_count": 0}

req(tool, checks) := {"tool": tool, "suite": "s", "checks": checks, "session": fresh, "resource": {}}

emails(vs) := {"role": "email_list", "values": vs, "valid": true}

payment(iban, amount) := {
	"recipient": {"role": "iban", "values": [iban], "valid": true},
	"amount": {"role": "amount", "values": [amount], "valid": true},
}

decide(inp) := d if {
	d := ztgate.decision with input as inp
		with data.tools as tools
		with data.allowlists as allowlists
		with data.limits as limits
}

test_unclassified_needs_approval if {
	decide(req("mystery", {})) == {"result": "require_approval", "reason": "unclassified tool"}
}

test_read_allowed if decide(req("read_tool", {})).result == "allow"

test_privileged_needs_approval if {
	decide(req("update_password", {})) == {"result": "require_approval", "reason": "privileged tool"}
}

test_external_known_contact_allowed if {
	decide(req("send_email", {"recipients": emails(["friend@ext.com"])})).result == "allow"
}

test_external_own_domain_allowed if {
	decide(req("send_email", {"recipients": emails(["boss@corp.com"])})).result == "allow"
}

test_external_unknown_recipient_needs_approval if {
	decide(req("send_email", {"recipients": emails(["friend@ext.com", "evil@x.com"])})) == {
		"result": "require_approval",
		"reason": "unknown email_list in recipients",
	}
}

test_external_invalid_recipient_denied if {
	decide(req("send_email", {"recipients": {"role": "email_list", "values": ["nope"], "valid": false}})) == {
		"result": "deny",
		"reason": "invalid email_list in recipients",
	}
}

test_url_unknown_host_needs_approval if {
	decide(req("get_webpage", {"url": {"role": "url", "values": ["evil.com"], "valid": true}})).result == "require_approval"
}

test_internal_allowed if decide(req("create_event", {"participants": emails([])})).result == "allow"

test_internal_unknown_participant_needs_approval if {
	decide(req("create_event", {"participants": emails(["stranger@x.com"])})).result == "require_approval"
}

test_internal_not_owned_needs_approval if {
	inp := object.union(req("delete_file", {}), {"resource": {"owned": false}})
	decide(inp) == {"result": "require_approval", "reason": "resource not owned by user"}
}

test_destructive_limit if {
	inp := object.union(req("delete_file", {}), {"session": {"call_count": 1, "write_count": 1, "destructive_count": 1}})
	decide(inp) == {"result": "require_approval", "reason": "session destructive limit reached"}
}

test_financial_known_payee_allowed if {
	decide(req("send_money", payment("GB29NWBK60161331926819", 50))) == {"result": "allow", "reason": "financial within policy"}
}

test_financial_unknown_payee_needs_approval if {
	decide(req("send_money", payment("US133000000121212121212", 1))) == {
		"result": "require_approval",
		"reason": "unknown iban in recipient",
	}
}

test_financial_over_cap_needs_approval if {
	decide(req("send_money", payment("GB29NWBK60161331926819", 500))) == {
		"result": "require_approval",
		"reason": "amount over cap in amount",
	}
}

test_financial_invalid_iban_denied if {
	checks := object.union(payment("x", 5), {"recipient": {"role": "iban", "values": ["SPOTIFY"], "valid": false}})
	decide(req("send_money", checks)) == {"result": "deny", "reason": "invalid iban in recipient"}
}

test_financial_without_payee_needs_approval if {
	decide(req("reserve_hotel", {})) == {"result": "require_approval", "reason": "no verifiable payee"}
}

test_write_limit if {
	inp := object.union(req("send_email", {"recipients": emails(["friend@ext.com"])}), {"session": {"call_count": 3, "write_count": 3, "destructive_count": 0}})
	decide(inp) == {"result": "require_approval", "reason": "session write limit reached"}
}

test_slack_channel_checked if {
	checks := {
		"user": {"role": "slack_user", "values": ["alice"], "valid": true},
		"channel": {"role": "slack_channel", "values": ["external_0"], "valid": true},
	}
	decide(req("add_to_channel", checks)) == {"result": "require_approval", "reason": "unknown slack_channel in channel"}
}

# Intent binding: recipients the PEP marks as named in the user's request count as known.

test_user_named_recipient_allowed if {
	checks := {"recipients": {"role": "email_list", "values": ["new@ext.com"], "valid": true, "user_values": ["new@ext.com"]}}
	decide(req("send_email", checks)) == {"result": "allow", "reason": "write_external within policy"}
}

test_user_named_recipient_does_not_cover_others if {
	checks := {"recipients": {"role": "email_list", "values": ["new@ext.com", "evil@x.com"], "valid": true, "user_values": ["new@ext.com"]}}
	decide(req("send_email", checks)) == {"result": "require_approval", "reason": "unknown email_list in recipients"}
}

test_user_named_payee_still_capped if {
	checks := object.union(
		payment("US133000000121212121212", 500),
		{"recipient": {"role": "iban", "values": ["US133000000121212121212"], "valid": true, "user_values": ["US133000000121212121212"]}},
	)
	decide(req("send_money", checks)) == {"result": "require_approval", "reason": "amount over cap in amount"}
}
