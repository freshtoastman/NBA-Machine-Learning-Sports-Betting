"""Store the closing line of every finished frozen game (web/data/closing_lines.json).

Incremental: a game already stored is never fetched again, so a normal run makes one
request per recent date plus one per new game. Never blocks the pipeline.

    PYTHONPATH=. python scripts/collect_closing_lines.py            # last 4 days
    PYTHONPATH=. python scripts/collect_closing_lines.py --since 2026-10-20
"""
import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.Utils import ClosingLines  # noqa: E402
from src.Utils import net as _net  # noqa: E402,F401  (side effect: IPv4-only outbound HTTP)

DATA_DIR = ROOT / "web" / "data"
DAYS_BACK = 4


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", type=date.fromisoformat, default=date.today() - timedelta(days=DAYS_BACK))
    since = ap.parse_args(argv).since
    games = ClosingLines.load(DATA_DIR)
    added = 0
    for path in sorted(DATA_DIR.glob("????-??-??.json")):
        day = date.fromisoformat(path.stem)
        if not since <= day <= date.today():
            continue
        try:
            new = ClosingLines.fetch_closes(day, skip=games)
        except Exception as exc:  # noqa: BLE001 - a failed date is retried next run
            print(f"  {day}: closing lines failed: {exc}")
            continue
        games.update(new)
        added += len(new)
    if added:
        ClosingLines.save(DATA_DIR, games)
    print(f"Closing lines: {added} added, {len(games)} stored")
    return added


if __name__ == "__main__":
    main()
