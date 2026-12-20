"""Mock helpdesk-slot database behind check_slot_availability / book_helpdesk_slot.

Deterministic (fixed seed), so the Colab notebook and the laptop get the same data.
"""
from __future__ import annotations

import random
import sqlite3
from datetime import date, timedelta

from formbuddy.config import TOOL_DB_DIR

DB_PATH = TOOL_DB_DIR / "helpdesk.sqlite"
START, END = date(2026, 12, 21), date(2027, 1, 29)
TIMES = ["10:00", "11:00", "12:00", "14:00", "15:00", "16:00"]
HOLIDAYS = {date(2026, 12, 25), date(2027, 1, 1), date(2027, 1, 26)}
PREBOOKED_SHARE = 0.35
SEED = 613


def build(db_path=DB_PATH) -> int:
    """(Re)create the helpdesk SQLite DB: weekday slots, holidays closed, ~35% pre-booked. Returns the slot count."""
    rng = random.Random(SEED)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    con = sqlite3.connect(db_path)
    con.executescript(
        """
        CREATE TABLE slots (
            slot_id     TEXT PRIMARY KEY,   -- e.g. 2026-12-28T10:00
            slot_date   TEXT NOT NULL,      -- ISO date
            slot_time   TEXT NOT NULL,      -- HH:MM
            booked      INTEGER NOT NULL DEFAULT 0,
            booking_ref TEXT
        );
        CREATE TABLE holidays (holiday_date TEXT PRIMARY KEY, name TEXT);
        """
    )
    con.executemany(
        "INSERT INTO holidays VALUES (?, ?)",
        [("2026-12-25", "Christmas"), ("2027-01-01", "New Year"), ("2027-01-26", "Republic Day")],
    )
    rows = []
    d = START
    while d <= END:
        if d.weekday() < 5 and d not in HOLIDAYS:
            for t in TIMES:
                booked = rng.random() < PREBOOKED_SHARE
                ref = f"HD-{rng.randint(10000, 99999)}" if booked else None
                rows.append((f"{d.isoformat()}T{t}", d.isoformat(), t, int(booked), ref))
        d += timedelta(days=1)
    con.executemany("INSERT INTO slots VALUES (?, ?, ?, ?, ?)", rows)
    con.commit()
    con.close()
    return len(rows)
