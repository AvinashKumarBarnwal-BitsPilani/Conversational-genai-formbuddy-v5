import pytest

from formbuddy.data.field_types import classify_label, get_type, type_names


@pytest.mark.parametrize(
    "label, expected",
    [
        ("DATE:", "date"),
        ("Date Received", "date"),
        ("Coupon Expiration Date", "date"),
        ("FAX NO.:", "fax"),
        ("FAX NUMBER:", "fax"),
        ("PHONE NUMBER:", "phone"),
        ("Telephone", "phone"),
        ("Signature of Initiator", "signature"),
        ("APPROVED BY:", "person_name"),
        ("TO:", "person_name"),
        ("Name of Account", "organisation"),
        ("Division Name", "organisation"),
        ("Supplier", "organisation"),
        ("Number of Stores", "quantity"),
        ("NUMBER OF PAGES INCLUDING COVER SHEET:", "quantity"),
        ("Project No.", "reference_number"),
        ("Coupon Value", "amount"),
        ("Zip Code", "postal_code"),
        ("SUBJECT:", "free_text"),
        ("Yes", "choice"),
        ("recasing", "unknown"),
        ("", "unknown"),
    ],
)
def test_classify_label(label, expected):
    """Real FUNSD labels map to the expected field type (priority order respected)."""
    assert classify_label(label) == expected


def test_whole_token_match_not_substring():
    """Keywords match whole tokens only: "to" must not fire inside "total"."""
    assert classify_label("Total") == "amount"


def test_every_type_has_bilingual_rule():
    """Every field type has an English and a Hindi rule and a validator spec."""
    for name in type_names():
        ft = get_type(name)
        assert ft.rule_en and ft.rule_hi and ft.name_hi
        assert ft.validator.get("kind")
