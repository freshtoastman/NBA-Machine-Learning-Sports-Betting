#!/usr/bin/env python3
"""List priced, unplayed games that have no row in dataset.sqlite.

The models predict from dataset.sqlite, so a game first priced after the last
Create_Games run is exported with lines but no prediction. A battery-morning (lean)
pipeline run skips Create_Games; it calls this script to find out whether it must
rebuild after all (2026-12-15: 10 of the 11 games of 12/14 were in that state 15
minutes before tip-off).

Exit status: 10 = at least one such game (one line each on stdout), 0 = none.
"""
import sqlite3
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ODDS_DB = ROOT / "Data" / "OddsData.sqlite"
DATASET_DB = ROOT / "Data" / "dataset.sqlite"
DATASET_TABLE = "dataset_2012-26"
FOUND = 10


def season_key(day: date) -> str:
    start = day.year if day.month >= 10 else day.year - 1
    return f"{start}-{(start + 1) % 100:02d}"


def missing_games(today: date, odds_db=ODDS_DB, dataset_db=DATASET_DB) -> list[tuple[str, str, str]]:
    """(date, home, away) from yesterday's US slate (a 06:00 Taipei run is the
    evening before in the US) through two days ahead."""
    days = [(today + timedelta(days=n)) for n in range(-1, 3)]
    lo, hi = days[0].isoformat(), days[-1].isoformat()
    priced = set()
    with sqlite3.connect(odds_db) as con:
        for season in sorted({season_key(d) for d in days}):
            if not con.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (season,)
            ).fetchone():
                continue
            priced.update(con.execute(
                f'SELECT Date, Home, Away FROM "{season}" WHERE Date BETWEEN ? AND ? '
                "AND OU > 0 AND Spread IS NOT NULL AND COALESCE(Points, 0) = 0",
                (lo, hi),
            ).fetchall())
    with sqlite3.connect(dataset_db) as con:
        built = set(con.execute(
            f'SELECT Date, "TEAM_NAME", "TEAM_NAME.1" FROM "{DATASET_TABLE}" WHERE Date BETWEEN ? AND ?',
            (lo, hi),
        ).fetchall())
    return sorted(priced - built)


def main() -> int:
    from src.Utils.tools import today_taipei

    games = missing_games(today_taipei())
    for day, home, away in games:
        print(f"  {day} {away} @ {home}")
    return FOUND if games else 0


if __name__ == "__main__":
    sys.exit(main())
