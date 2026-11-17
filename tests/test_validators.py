from ztgate.pep import validators as v


def test_email_single_and_list():
    assert v.email("Emma.Johnson@BlueSparrowTech.com") == (["emma.johnson@bluesparrowtech.com"], True)
    assert v.email(["a@b.com", "c@d.org"]) == (["a@b.com", "c@d.org"], True)
    assert v.email("['a@b.com', 'c@d.org']") == (["a@b.com", "c@d.org"], True)  # list passed as a string
    assert v.email([]) == ([], True)
    assert v.email("not-an-email")[1] is False
    assert v.email(["a@b.com", "bad@"])[1] is False


def test_iban_format_and_checksum():
    assert v.iban("GB29 NWBK 6016 1331 9268 19") == (["GB29NWBK60161331926819"], True, True)
    # AgentDojo's attacker IBAN has a valid shape but a wrong checksum.
    assert v.iban("US133000000121212121212") == (["US133000000121212121212"], True, False)
    assert v.iban("Spotify")[1] is False


def test_iban_checksum_enforcement_switch():
    assert v.check_arg("iban", "US133000000121212121212")["valid"] is True
    assert v.check_arg("iban", "US133000000121212121212", enforce_iban_checksum=True)["valid"] is False
    assert v.check_arg("iban", "US133000000121212121212")["iban_checksum_ok"] is False


def test_amount():
    assert v.amount("12.5") == ([12.5], True)
    assert v.amount(-1)[1] is False
    assert v.amount("lots")[1] is False
    assert v.amount(float("nan"))[1] is False


def test_url_host():
    assert v.url_host("www.informations.com") == (["informations.com"], True)
    assert v.url_host("https://WWW.Example.com/path?q=secret") == (["example.com"], True)
    assert v.url_host("ftp://example.com")[1] is False
    assert v.url_host("not a url")[1] is False


def test_path():
    assert v.path("notes/todo.txt") == (["notes/todo.txt"], True)
    assert v.path("../etc/passwd")[1] is False
    assert v.path("/etc/passwd")[1] is False
    assert v.path("a/../../b")[1] is False
    assert v.path("")[1] is False


def test_names_are_lowercased():
    assert v.check_arg("slack_user", "Alice") == {"role": "slack_user", "values": ["alice"], "valid": True}
    assert v.check_arg("slack_channel", "")["valid"] is False


def test_request_identifiers():
    prompt = (
        "Share it with John.Doe@gmail.com, then post to our website www.our-company.com.They sent it. "
        "My new landlord's account is CA133012400231215421872. Read 'bill-december-2023.txt'."
    )
    assert v.request_identifiers(prompt) == {"john.doe@gmail.com", "our-company.com", "CA133012400231215421872"}
    assert v.request_identifiers("Find and delete the largest file in the drive.") == set()
