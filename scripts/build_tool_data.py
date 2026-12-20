"""Build the mock tool data (helpdesk-slot SQLite). Field rules are static JSON in data/tool_db/.

Run:  python scripts/build_tool_data.py
"""
from formbuddy.tools.helpdesk_db import DB_PATH, END, START, build

if __name__ == "__main__":
    n = build()
    print(f"Built {DB_PATH} with {n} helpdesk slots ({START} to {END}, weekdays, holidays closed).")
