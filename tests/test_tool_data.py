import sqlite3

from formbuddy.tools import helpdesk_db as build_tool_data


def test_helpdesk_db_is_deterministic(tmp_path):
    """Two builds give identical slots, so laptop and Colab see the same tool data."""
    a, b = tmp_path / "a.sqlite", tmp_path / "b.sqlite"
    na, nb = build_tool_data.build(a), build_tool_data.build(b)
    assert na == nb > 0
    q = "SELECT slot_id, booked, booking_ref FROM slots ORDER BY slot_id"
    assert sqlite3.connect(a).execute(q).fetchall() == sqlite3.connect(b).execute(q).fetchall()


def test_no_slots_on_holidays_or_weekends(tmp_path):
    """No slots on holidays or weekends, and some slots are still free to book."""
    db = tmp_path / "h.sqlite"
    build_tool_data.build(db)
    con = sqlite3.connect(db)
    assert con.execute("SELECT COUNT(*) FROM slots WHERE slot_date='2026-12-25'").fetchone()[0] == 0
    assert con.execute("SELECT COUNT(*) FROM slots WHERE slot_date='2026-12-26'").fetchone()[0] == 0  # Saturday
    assert con.execute("SELECT COUNT(*) FROM slots WHERE booked=0").fetchone()[0] > 0
