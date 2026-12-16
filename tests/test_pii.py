"""Phase 4: personal-identifier patterns (architecture §6.5)."""

from __future__ import annotations

from app.gate.pii import find_pii


def test_pan_matches_whole_token():
    assert find_pii("My PAN is ABCDE1234F please check")
    assert not find_pii("ABCDE1234")  # incomplete
    assert not find_pii("XABCDE1234F")  # not a whole token


def test_aadhaar_grouped_digits():
    assert find_pii("Aadhaar 1234 5678 9012 on file")
    assert find_pii("id 1234-5678-9012")


def test_phone_with_optional_country_code():
    assert find_pii("Call +91 9876543210")
    assert find_pii("mobile 9876543210")
    assert not find_pii("minimum SIP of 100")


def test_email_otp_account_and_named_identifiers():
    assert find_pii("email me at user@example.com")
    assert find_pii("send the OTP now")
    assert find_pii("one time password please")
    assert find_pii("my folio number is secret")
    assert find_pii("account number needed")
    assert find_pii("here is my pan card")
    assert find_pii("aadhaar details")
    assert find_pii("permanent account number query")


def test_clean_factual_questions_have_no_pii():
    assert not find_pii("What is the expense ratio of HDFC Mid Cap Fund?")
    assert not find_pii("What is the minimum SIP of 100 rupees?")
    assert not find_pii("What is the ELSS lock-in period?")
