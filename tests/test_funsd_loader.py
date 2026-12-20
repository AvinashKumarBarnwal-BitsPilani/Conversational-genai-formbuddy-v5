"""Loader tests. Skipped if the FUNSD data is not present (it is not shipped with the repo)."""
import pytest

from formbuddy.config import funsd_dir
from formbuddy.data.funsd import iter_forms, load_form, norm_text

pytestmark = pytest.mark.skipif(
    not (funsd_dir() / "testing_data" / "annotations").is_dir(), reason="FUNSD not downloaded (set FUNSD_DIR)"
)


def test_split_sizes():
    """The local FUNSD copy has the official 149 train / 50 test forms."""
    assert sum(1 for _ in iter_forms("train")) == 149
    assert sum(1 for _ in iter_forms("test")) == 50


def test_fax_cover_sheet_pairs_and_boxes():
    """QA links and bboxes load correctly for a known form (fax cover sheet 82092117)."""
    f = load_form("82092117")
    assert f.split == "test" and f.image_path.exists()
    pairs = {p.question.text.strip(): p.answer.text for p in f.qa_pairs()}
    assert norm_text(pairs["DATE:"]) == "12/10/98"  # raw text is "12 /10 /98"
    date_q = next(e for e in f.entities if e.text.strip() == "DATE:")
    assert date_q.box == (102, 406, 147, 423)


def test_entity_at_tap_resolves_this_box():
    """A tap (x, y) resolves to the box under it: the offline version of "this box"."""
    f = load_form("82092117")
    # a tap just right of the "DATE:" label, on its filled-in answer
    hit = f.entity_at(190, 414)
    assert hit is not None and norm_text(hit.text) == "12/10/98"
    # a tap inside the label itself
    assert f.entity_at(120, 414).text.strip() == "DATE:"
