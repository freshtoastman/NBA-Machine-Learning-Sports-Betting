"""A lean (battery) pipeline run must rebuild the dataset when a priced game has no row."""
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import missing_dataset_games as mdg  # noqa: E402

PIPELINE = (ROOT / "scripts" / "daily_pipeline.sh").read_text(encoding="utf-8")


class MissingGamesTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.odds, self.ds = os.path.join(tmp.name, "o.sqlite"), os.path.join(tmp.name, "d.sqlite")
        rows = [
            ("2026-12-14", "ORL", "PHI", 211.5, -1.5, 0),     # has a dataset row
            ("2026-12-14", "DET", "BKN", 211.5, 8.5, 0),      # missing
            ("2026-12-14", "BOS", "WAS", 212.5, 8.5, 237),    # already played
            ("2026-12-14", "LAL", "NOP", None, None, 0),      # no line yet
            ("2026-12-12", "MEM", "MIL", 230.5, 8.5, 0),      # outside the window
        ]
        with sqlite3.connect(self.odds) as con:
            con.execute('CREATE TABLE "2026-27" (Date, Home, Away, OU, Spread, Points)')
            con.executemany('INSERT INTO "2026-27" VALUES (?,?,?,?,?,?)', rows)
        with sqlite3.connect(self.ds) as con:
            con.execute(f'CREATE TABLE "{mdg.DATASET_TABLE}" (Date, TEAM_NAME, "TEAM_NAME.1")')
            con.execute(f'INSERT INTO "{mdg.DATASET_TABLE}" VALUES (?,?,?)', ("2026-12-14", "ORL", "PHI"))

    def test_only_priced_unplayed_games_in_the_window(self):
        self.assertEqual(mdg.missing_games(date(2026, 12, 15), self.odds, self.ds),
                         [("2026-12-14", "DET", "BKN")])

    def test_season_key(self):
        self.assertEqual(mdg.season_key(date(2026, 12, 31)), "2026-27")
        self.assertEqual(mdg.season_key(date(2027, 1, 1)), "2026-27")


class LeanRebuildTest(unittest.TestCase):
    def _run(self, lean, rc):
        block = re.search(r"^# 4c\..*?(?=^# 5\. Export)", PIPELINE, re.S | re.M).group(0)
        with tempfile.TemporaryDirectory() as tmp:
            log = os.path.join(tmp, "log")
            stub = ('python() { echo "RAN $1" >> "$LOG_FILE"; '
                    f'case "$1" in *missing*) return {rc};; *Create_Games*) return 1;; esac; }}\n')
            proc = subprocess.run(
                ["/bin/bash", "-c", f'set -euo pipefail\nLOG_FILE="{log}"\nBATTERY_LEAN={lean}\n{stub}{block}\necho END'],
                capture_output=True, text=True)
            self.assertEqual(proc.stdout.strip(), "END", proc.stderr)   # never fatal
            return open(log).read() if os.path.exists(log) else ""

    def test_rebuilds_only_when_a_game_is_missing(self):
        log = self._run(1, 10)
        self.assertLess(log.index("RAN scripts/export_predictions.py"), log.index("Create_Games.py"))
        self.assertIn("WARNING: lean Create_Games failed", log)
        self.assertNotIn("Create_Games", self._run(1, 0))
        self.assertIn("missing_dataset_games failed (exit 1)", self._run(1, 1))
        self.assertEqual(self._run(0, 10), "")


if __name__ == "__main__":
    unittest.main()
