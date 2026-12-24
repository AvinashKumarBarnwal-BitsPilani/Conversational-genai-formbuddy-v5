"""Reply layer: number/date/time/currency normalisation for TTS (no models needed)."""
import pytest

from formbuddy.response.normalize import has_latin_leftovers, hi_number, speakable


@pytest.mark.parametrize("n, words", [(5, "पाँच"), (25, "पच्चीस"), (99, "निन्यानवे"), (100, "एक सौ"), (2026, "दो हज़ार छब्बीस"),
                                      (125000, "एक लाख पच्चीस हज़ार"), (30000000, "तीन करोड़")])
def test_hindi_numbers(n, words):
    """Hindi number words, Indian system (लाख, करोड़)."""
    assert hi_number(n) == words


@pytest.mark.parametrize("text, lang, want", [
    ("Write it as 25/12/2026 [1-F4][RULE-date].", "en", "Write it as twenty-fifth December twenty twenty-six."),
    ("25/12/2026 लिखें", "hi", "पच्चीस दिसंबर दो हज़ार छब्बीस लिखें"),
    ("12/10/98", "hi", "बारह अक्टूबर उन्नीस सौ अट्ठानवे"),
    ("25/13/2026 गलत है", "hi", "पच्चीस, तेरह, दो हज़ार छब्बीस गलत है"),  # impossible date: no invented month
    ("2026-12-28 को 11:00 बजे", "hi", "अट्ठाईस दिसंबर दो हज़ार छब्बीस को सुबह ग्यारह बजे"),
    ("at 14:30", "en", "at two thirty p m"),
    ("₹2,500", "en", "two thousand, five hundred rupees"),
    ("Rs. 1,25,000", "hi", "एक लाख पच्चीस हज़ार रुपये"),
    ("(336) 335-7392", "en", "three three six, three three five, seven three nine two"),
    ("Format DD/MM/YYYY", "en", "Format day, month, year"),
])
def test_speakable(text, lang, want):
    """Dates, times, money, phone numbers and format strings become words; citations disappear."""
    assert speakable(text, lang) == want


def test_hindi_speech_has_no_unreadable_english_for_form_words():
    """English form words inside a Hindi reply are spelled in Devanagari, so the Hindi voice can say them."""
    out = speakable("FAX NUMBER और DATE बॉक्स में लिखें", "hi")
    assert has_latin_leftovers(out) == [] and "फ़ैक्स नंबर" in out and "डेट" in out


# ---------------------------------------------------------------- gist + composed reply
def test_gist_keeps_two_sentences_and_moves_the_rest_to_screen():
    """'Speak the gist, show the details': sentence 3+ goes to the screen."""
    from formbuddy.response.gist import split_gist

    spoken, screen = split_gist("Write the date. Use DD/MM/YYYY. For example 25/12/2026. Do not use words.", ["Example: 25/12/2026"])
    assert spoken == "Write the date. Use DD/MM/YYYY." and screen[:2] == ["For example 25/12/2026.", "Do not use words."]


def test_gist_handles_hindi_danda_and_very_long_sentences():
    """Hindi sentences end with ।; one over-long sentence is cut at a comma within the word budget."""
    from formbuddy.response.gist import MAX_WORDS, split_gist

    spoken, _ = split_gist("तारीख लिखें। फ़ॉर्मेट DD/MM/YYYY है। उदाहरण 25/12/2026 है।", [])
    assert spoken == "तारीख लिखें। फ़ॉर्मेट DD/MM/YYYY है।"
    long = "Write " + ", ".join(f"part {i}" for i in range(40)) + "."
    spoken, screen = split_gist(long, [])
    assert len(spoken.split()) <= MAX_WORDS and screen


def test_compose_chooses_views_from_context_and_marks_the_box():
    """A resolved box -> marked image; options -> buttons; tool evidence -> table; citations never spoken."""
    from helpers import fax_form
    from PIL import Image

    from formbuddy.dialogue.manager import TurnResult
    from formbuddy.dialogue.state import DialogueState
    from formbuddy.grounding.evidence import EvidenceStore
    from formbuddy.response.reply import compose

    st = DialogueState()
    v = fax_form()
    rec = st.add_form("fax.png", v.quality, v.triage, v.description)
    store = EvidenceStore()
    store.add_form(rec)
    store.add_tool("get_field_rules", {"record_id": "RULE-date", "name_en": "Date", "rule_en": "Write DD/MM/YYYY.", "example": "24/12/2026"})
    turn = TurnResult("Write the date as DD/MM/YYYY [1-F4][RULE-date].", ["Example 24/12/2026"], "en", ["1-F4", "RULE-date"],
                      highlight=[{"form": 1, "field": "F4", "label": "DATE:", "bbox": (102, 406, 147, 423), "value_bbox": (184, 405, 233, 423), "n": 1}],
                      options=["Yes / हाँ", "No / नहीं"])
    img = Image.new("RGB", (754, 1000), "white")
    r = compose(turn, store, {1: img})
    assert r.modes[:2] == ["marked_image", "buttons"] and "table" in r.modes
    assert "[" not in r.spoken_text and "day, month, year" in r.spoken_text
    assert r.image.getpixel((150, 414)) != (255, 255, 255)  # the box outline was drawn
    assert "RULE-date" in r.table_md and "1-F4" in r.table_md


def test_numbered_list_is_not_split_into_sentences():
    """'1. Fax:  2. TO:' is one list, so a clarification is never cut to 'Which box do you mean? 1.'."""
    from formbuddy.response.gist import sentences

    assert sentences("Which box do you mean? 1. Fax:  2. TO:") == ["Which box do you mean?", "1. Fax:  2. TO:"]


def test_language_kept_for_digit_only_answer():
    """Typing '3' to pick a box keeps the Hindi conversation in Hindi."""
    from formbuddy.dialogue.manager import _lang_of_text

    assert _lang_of_text("3", "hi") == "hi"
    assert _lang_of_text("date", "hi") == "en"
    assert _lang_of_text("तारीख", "en") == "hi"


def test_indian_phone_numbers_are_read_digit_by_digit():
    """'98765 43210' (the phone rule's own example) was read as 'ninety-eight thousand ...'."""
    from formbuddy.response.normalize import speakable

    assert speakable("98765 43210", "en") == "nine eight seven six five, four three two one zero"
    assert speakable("(022) 2345 6789", "hi").startswith("शून्य दो दो")
    assert "हज़ार" in speakable("₹2,500", "hi")  # money still read as an amount
