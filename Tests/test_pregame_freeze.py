import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.Utils import FrozenRecord, Policy, PregameFreeze


def _pregame_game(**over):
    g = {
        "home_team": "Boston Celtics", "away_team": "New York Knicks",
        "winner": "home", "home_confidence": 61.0, "away_confidence": 39.0,
        "home_team_odds": -150, "away_team_odds": 130,
        "ou_pick": "OVER", "ou_value": 220.5, "ou_confidence": 55.0,
        "spread": 3.5, "ats_model_pick": "home", "ats_model_home_prob": 54.0,
        "ats_model_confidence": 54.0, "ats_value_edge": 4.0, "ats_is_value": False,
        "ats_shadow_value": False, "ats_reference_only": True,
        "value_side": "home", "is_value": False, "ml_shadow_value": True, "ml_shadow_golden": False,
        "home_score": None, "away_score": None, "actual_winner": None,
        "ml_correct": None, "ats_winner": None, "ats_cover_margin": None, "ou_correct": None,
    }
    g.update(over)
    return g


class TestApplyFreeze(unittest.TestCase):
    def test_first_pregame_export_writes_unlocked_block(self):
        games = {"K": _pregame_game()}
        PregameFreeze.apply_freeze(None, games, "2026-10-20T06:00:00")
        block = games["K"]["pregame"]
        self.assertFalse(block["locked"])
        self.assertEqual(block["revisions"], 1)
        self.assertEqual(block["frozen_at"], "2026-10-20T06:00:00")
        self.assertEqual(block["spread"], 3.5)
        self.assertFalse(games["K"]["pregame_missing"])

    def test_later_pregame_export_refreshes_block(self):
        prev = {"K": _pregame_game()}
        PregameFreeze.apply_freeze(None, prev, "2026-10-20T06:00:00")
        fresh = {"K": _pregame_game(spread=4.5, ats_model_pick="away")}
        PregameFreeze.apply_freeze(prev, fresh, "2026-10-21T06:00:00")
        block = fresh["K"]["pregame"]
        self.assertFalse(block["locked"])
        self.assertEqual(block["revisions"], 2)
        self.assertEqual(block["spread"], 4.5)
        self.assertEqual(block["ats_model_pick"], "away")

    def test_result_locks_block_and_grades_against_frozen_lines(self):
        prev = {"K": _pregame_game()}
        PregameFreeze.apply_freeze(None, prev, "2026-10-21T06:00:00")
        # Post-game re-run: closing spread moved to 6.5, model now says away.
        fresh = {"K": _pregame_game(spread=6.5, winner="away", ats_model_pick="away",
                                    ou_value=225.5, home_score=110, away_score=105,
                                    actual_winner="home", ml_correct=False,
                                    ats_winner="away", ats_cover_margin=-1.5)}
        PregameFreeze.apply_freeze(prev, fresh, "2026-10-22T06:00:00")
        g = fresh["K"]
        self.assertTrue(g["pregame"]["locked"])
        self.assertEqual(g["pregame"]["locked_at"], "2026-10-22T06:00:00")
        # Frozen prediction is what is shown…
        self.assertEqual(g["winner"], "home")
        self.assertEqual(g["ats_model_pick"], "home")
        self.assertEqual(g["spread"], 3.5)
        self.assertEqual(g["ou_value"], 220.5)
        # …and graded against the frozen spread (home by 5 covers 3.5, not 6.5).
        self.assertTrue(g["ml_correct"])
        self.assertEqual(g["ats_winner"], "home")
        self.assertEqual(g["ats_cover_margin"], 1.5)
        self.assertEqual(g["actual_ou_result"], "UNDER")
        self.assertFalse(g["ou_correct"])
        # The closing numbers stay visible for comparison.
        self.assertEqual(g["closing"]["spread"], 6.5)
        self.assertEqual(g["closing"]["ats_winner"], "away")

    def test_locked_block_survives_further_exports(self):
        prev = {"K": _pregame_game()}
        PregameFreeze.apply_freeze(None, prev, "t1")
        done = {"K": _pregame_game(home_score=100, away_score=90, actual_winner="home")}
        PregameFreeze.apply_freeze(prev, done, "t2")
        again = {"K": _pregame_game(spread=9.5, winner="away", home_score=100, away_score=90,
                                    actual_winner="home")}
        PregameFreeze.apply_freeze(done, again, "t3")
        self.assertEqual(again["K"]["pregame"]["locked_at"], "t2")
        self.assertEqual(again["K"]["spread"], 3.5)
        self.assertEqual(again["K"]["winner"], "home")

    def test_live_game_locks_block(self):
        prev = {"K": _pregame_game()}
        PregameFreeze.apply_freeze(None, prev, "t1")
        live = {"K": _pregame_game(spread=5.5, live_status="Q2 3:12", live_home_score=40, live_away_score=38)}
        PregameFreeze.apply_freeze(prev, live, "t2")
        self.assertTrue(live["K"]["pregame"]["locked"])
        self.assertEqual(live["K"]["spread"], 3.5)
        self.assertIsNone(live["K"]["ml_correct"])  # not graded until a final score exists

    def test_scheduled_tipoff_locks_block_without_score(self):
        # 19:00 ET tip = 23:00Z; an export at 21:00 ET (09:00+08:00 next day) that
        # could not reach the live scoreboard must still lock, not re-snapshot.
        prev = {"K": _pregame_game(tipoff_utc="2026-10-23T23:00:00Z")}
        PregameFreeze.apply_freeze(None, prev, "2026-10-23T22:14:00+08:00")
        self.assertFalse(prev["K"]["pregame"]["locked"])
        late = {"K": _pregame_game(spread=4.5, tipoff_utc="2026-10-23T23:00:00Z")}
        PregameFreeze.apply_freeze(prev, late, "2026-10-24T09:00:22+08:00")
        self.assertTrue(late["K"]["pregame"]["locked"])
        self.assertEqual(late["K"]["pregame"]["spread"], 3.5)
        self.assertEqual(late["K"]["pregame"]["revisions"], 1)

    def test_missing_tipoff_falls_back_to_previous_export(self):
        # The schedule fetch failed on the late export: the tip-off time saved by
        # the previous export must still lock the block.
        prev = {"K": _pregame_game(tipoff_utc="2026-12-20T23:00:00Z", tipoff_et="18:00 ET")}
        PregameFreeze.apply_freeze(None, prev, "2026-12-20T22:05:00+08:00")
        late = {"K": _pregame_game(spread=4.5)}
        PregameFreeze.apply_freeze(prev, late, "2026-12-21T08:23:28+08:00")
        self.assertTrue(late["K"]["pregame"]["locked"])
        self.assertEqual(late["K"]["pregame"]["spread"], 3.5)
        self.assertEqual(late["K"]["tipoff_utc"], "2026-12-20T23:00:00Z")
        self.assertEqual(late["K"]["tipoff_et"], "18:00 ET")

    def test_missing_tipoff_before_tip_still_refreshes(self):
        prev = {"K": _pregame_game(tipoff_utc="2026-12-21T03:00:00Z")}
        PregameFreeze.apply_freeze(None, prev, "2026-12-20T22:05:00+08:00")
        fresh = {"K": _pregame_game(spread=4.5)}
        PregameFreeze.apply_freeze(prev, fresh, "2026-12-21T08:23:28+08:00")
        self.assertFalse(fresh["K"]["pregame"]["locked"])
        self.assertEqual(fresh["K"]["pregame"]["spread"], 4.5)

    def test_export_before_tipoff_still_refreshes(self):
        prev = {"K": _pregame_game(tipoff_utc="2026-10-24T02:00:00Z")}  # 22:00 ET
        PregameFreeze.apply_freeze(None, prev, "2026-10-23T22:14:00+08:00")
        fresh = {"K": _pregame_game(spread=4.5, tipoff_utc="2026-10-24T02:00:00Z")}
        PregameFreeze.apply_freeze(prev, fresh, "2026-10-24T09:00:22+08:00")  # 21:00 ET
        self.assertFalse(fresh["K"]["pregame"]["locked"])
        self.assertEqual(fresh["K"]["pregame"]["spread"], 4.5)
        self.assertEqual(fresh["K"]["pregame"]["revisions"], 2)

    def test_game_first_seen_with_result_has_no_snapshot(self):
        fresh = {"K": _pregame_game(home_score=100, away_score=90, actual_winner="home")}
        PregameFreeze.apply_freeze(None, fresh, "t1")
        self.assertIsNone(fresh["K"]["pregame"])
        self.assertTrue(fresh["K"]["pregame_missing"])
        self.assertEqual(PregameFreeze.frozen_games(fresh.items()), [])

    def test_push_on_frozen_spread(self):
        prev = {"K": _pregame_game(spread=5.0)}
        PregameFreeze.apply_freeze(None, prev, "t1")
        done = {"K": _pregame_game(spread=6.0, home_score=105, away_score=100, actual_winner="home")}
        PregameFreeze.apply_freeze(prev, done, "t2")
        self.assertEqual(done["K"]["ats_winner"], "push")


class TestFrozenRecord(unittest.TestCase):
    def setUp(self):
        Policy.reload()
        self.addCleanup(Policy.reload)
        patcher = mock.patch.object(Policy, "_config", return_value={
            "ats-policy": {"value_flag_enabled": False, "effective_from": "2026-10-02",
                           "reopen_min_frozen_picks": 2, "reopen_ci_lower_pct": 52.4},
            "ml-value-policy": {"value_flag_enabled": False, "effective_from": "2026-10-04",
                                "reopen_min_frozen_picks": 2, "reopen_roi_ci_lower_pct": 0.0},
            "ou-policy": {"pick_enabled": False, "effective_from": "2026-10-13",
                          "reopen_min_frozen_picks": 2, "reopen_ci_lower_pct": 52.4},
        })
        patcher.start()
        self.addCleanup(patcher.stop)

    def _write_day(self, d: Path, iso: str, games: dict):
        (d / f"{iso}.json").write_text(json.dumps({"date": iso, "games": games}), encoding="utf-8")

    def test_only_locked_games_are_graded(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            # Day 1: two frozen + graded games, one legacy game without a block.
            prev = {"A": _pregame_game(ats_shadow_value=True), "B": _pregame_game(winner="away", value_side="away")}
            PregameFreeze.apply_freeze(None, prev, "t1")
            done = {"A": _pregame_game(home_score=110, away_score=100, actual_winner="home"),
                    "B": _pregame_game(home_score=110, away_score=100, actual_winner="home"),
                    "C": _pregame_game(home_score=90, away_score=100, actual_winner="away")}
            PregameFreeze.apply_freeze(prev, done, "t2")
            self._write_day(d, "2026-10-21", done)
            # Day 2: a pre-game (unlocked) game.
            pend = {"D": _pregame_game()}
            PregameFreeze.apply_freeze(None, pend, "t3")
            self._write_day(d, "2026-10-22", pend)
            # A file before `since` is ignored.
            self._write_day(d, "2026-04-10", {"Z": done["A"]})

            out = FrozenRecord.write_frozen_record(d, since="2026-10-02")
            self.assertEqual(out["frozen_games"], 2)
            self.assertEqual(out["graded_games"], 2)
            self.assertEqual(out["pending_games"], 1)
            self.assertEqual(out["legacy_graded_games_without_block"], 0)
            self.assertEqual(out["settled_without_prediction"], 0)
            self.assertEqual([m["game"] for m in out["games_without_pregame_snapshot"]], ["C"])
            self.assertEqual(out["ml"]["wins"], 1)
            self.assertEqual(out["ml"]["losses"], 1)
            self.assertEqual(out["ats_model"]["n"], 2)           # home covers 3.5 twice
            self.assertEqual(out["ats_shadow_value"]["n"], 1)
            self.assertFalse(out["reopen"]["ats"]["met"])       # n=1 < 2
            # ML shadow: A on home at -150 won (+0.667), B on away at +130 lost (-1)
            r = out["ml_shadow_value_roi"]
            self.assertEqual(r["n"], 2)
            self.assertAlmostEqual(r["roi_pct"], round(100 * (0.6667 - 1) / 2, 1), places=0)
            self.assertFalse(out["reopen"]["ml_value"]["met"])
            self.assertIn("2026-27", out["by_season"])
            self.assertTrue((d / "frozen_record.json").exists())

    def test_market_baseline_on_the_same_frozen_games(self):
        """Favourite record, model-vs-market log loss and the line-move split are
        computed from the frozen moneyline / spread of the graded games only."""
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            prev = {
                # Model on the favourite (home -150), line moved 2 toward it, wins.
                "A": _pregame_game(spread_first=1.5),
                # Model on the dog (away +130) against the favourite, line flat, loses.
                "B": _pregame_game(winner="away", home_confidence=45.0, away_confidence=55.0,
                                   spread_first=3.5),
                # Model on the favourite, line moved 4 against it, wins anyway.
                "C": _pregame_game(spread_first=7.5),
            }
            PregameFreeze.apply_freeze(None, prev, "t1")
            done = {k: dict(g, home_score=110, away_score=100, actual_winner="home")
                    for k, g in prev.items()}
            PregameFreeze.apply_freeze(prev, done, "t2")
            self._write_day(d, "2026-10-21", done)

            out = FrozenRecord.write_frozen_record(d, since="2026-10-02")
            mb = out["market_baseline"]
            self.assertEqual((mb["favorite"]["wins"], mb["favorite"]["n"]), (3, 3))
            self.assertEqual((mb["model_when_disagreeing"]["wins"], mb["model_when_disagreeing"]["n"]), (0, 1))
            self.assertEqual(mb["n_prob"], 3)
            fair = (150 / 250) / (150 / 250 + 100 / 230)
            self.assertAlmostEqual(mb["logloss_market"], -math.log(fair), places=3)
            self.assertAlmostEqual(mb["logloss_model"],
                                   -(2 * math.log(0.61) + math.log(0.45)) / 3, places=3)
            self.assertLess(mb["logloss_market"], mb["logloss_model"])
            moved = out["ml_by_line_move"]
            self.assertEqual((moved["toward"]["wins"], moved["toward"]["n"]), (1, 1))
            self.assertEqual((moved["flat"]["wins"], moved["flat"]["n"]), (0, 1))
            self.assertEqual((moved["against"]["wins"], moved["against"]["n"]), (1, 1))

    def test_fair_home_prob_removes_the_vig(self):
        self.assertAlmostEqual(FrozenRecord.fair_home_prob(-110, -110), 0.5)
        self.assertGreater(FrozenRecord.fair_home_prob(-290, 235), 0.7)
        self.assertIsNone(FrozenRecord.fair_home_prob(None, 235))

    def test_odds_only_stub_is_frozen_but_not_graded(self):
        """Opening week: the export carries the line but no model output. The game
        locks like any other, but nothing can be graded and it must not count."""
        stub = {k: None for k in ("winner", "home_confidence", "away_confidence", "ou_pick",
                                  "ou_value", "ats_model_pick", "ats_model_home_prob", "value_side")}
        stub.update({"home_team": "Detroit Pistons", "away_team": "Boston Celtics", "spread": 2.5,
                     "is_value": False, "home_score": None, "away_score": None, "actual_winner": None})
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            prev = {"S": dict(stub)}
            PregameFreeze.apply_freeze(None, prev, "t1")
            self.assertFalse(prev["S"]["pregame"]["locked"])
            done = {"S": dict(stub, home_score=112, away_score=108, actual_winner="home")}
            PregameFreeze.apply_freeze(prev, done, "t2")
            self.assertTrue(done["S"]["pregame"]["locked"])
            self.assertIsNone(done["S"]["ml_correct"])
            self.assertEqual(done["S"]["ats_winner"], "home")  # the line itself is still settled
            self._write_day(d, "2026-10-20", done)
            out = FrozenRecord.write_frozen_record(d, since="2026-10-02")
            self.assertEqual(out["frozen_games"], 1)
            self.assertEqual(out["graded_games"], 0)
            self.assertEqual(out["settled_without_prediction"], 1)
            self.assertEqual(out["ml"]["n"], 0)
            self.assertEqual(out["ats_model"]["n"], 0)

    def test_american_profit(self):
        self.assertAlmostEqual(FrozenRecord.american_profit(130, True), 1.3)
        self.assertAlmostEqual(FrozenRecord.american_profit(-150, True), 0.6667, places=3)
        self.assertEqual(FrozenRecord.american_profit(-150, False), -1.0)
        self.assertIsNone(FrozenRecord.american_profit(None, True))



class PregameContextTest(unittest.TestCase):
    def test_snapshot_keeps_injuries_and_line_time_without_overlaying_them(self):
        from src.Utils.PregameFreeze import snapshot, overlay
        g = {"winner": "home", "spread": 3.5, "injuries_home": ["A (缺陣)"], "injuries_away": [],
             "spread_last_fetched_at": "2026-11-16T22:00:31+00:00", "line_source": "sbr_fanduel"}
        block = snapshot(g, "2026-11-17T06:02:00")
        self.assertEqual(block["injuries_home"], ["A (缺陣)"])
        self.assertEqual(block["spread_last_fetched_at"], "2026-11-16T22:00:31+00:00")
        after = {"winner": "away", "spread": 4.5, "injuries_home": []}
        overlay(after, block)
        self.assertEqual(after["injuries_home"], [])        # card field untouched
        self.assertEqual(after["winner"], "home")           # prediction restored


if __name__ == "__main__":
    unittest.main()
