import unittest

from src.Utils.LineMove import line_move_alert, source_change


class TestLineMoveAlert(unittest.TestCase):
    def test_small_move_is_not_flagged(self):
        self.assertIsNone(line_move_alert(6.5, 7.5, "home"))
        self.assertIsNone(line_move_alert(-3.5, -3.5, "away"))

    def test_missing_line_is_not_flagged(self):
        self.assertIsNone(line_move_alert(None, 3.5))
        self.assertIsNone(line_move_alert(3.5, None))

    def test_big_move_away_from_the_model_pick(self):
        # 2026-11-05 MIA @ GSW: 7.5 -> 3.5 while the model still said GSW 83.6%.
        alert = line_move_alert(7.5, 3.5, "home")
        self.assertEqual(alert, {"points": 4.0, "flip": False, "late_side": "away",
                                 "against_model": True, "mixed_source": False})

    def test_big_move_toward_the_model_pick(self):
        alert = line_move_alert(-9.5, -7.5, "home")
        self.assertEqual(alert["late_side"], "home")
        self.assertFalse(alert["against_model"])

    def test_flip_is_flagged_even_when_short(self):
        # +0.5 -> -0.5 is one point but the favourite changed.
        alert = line_move_alert(0.5, -0.5, "away")
        self.assertTrue(alert["flip"])
        self.assertEqual(alert["points"], 1.0)
        self.assertFalse(alert["against_model"])

    def test_odds_only_stub_has_no_model_side(self):
        # 2026-11-06 PHI @ CLE: CLE -1.5 at the opener, PHI -2.5 later.
        alert = line_move_alert(1.5, -2.5, None)
        self.assertTrue(alert["flip"])
        self.assertEqual(alert["late_side"], "away")
        self.assertIsNone(alert["against_model"])

    def test_opener_tag_is_the_same_book(self):
        alert = line_move_alert(7.5, 3.5, "home", "sbr_fanduel_open", "sbr_fanduel")
        self.assertFalse(alert["mixed_source"])

    def test_opener_from_another_book_is_marked(self):
        # 2026-10-25 TOR @ MIN: Fanatics opener TOR -5, FanDuel MIN -1.5.
        alert = line_move_alert(-5.0, 1.5, "home", "sbr_fanatics_open", "sbr_fanduel")
        self.assertTrue(alert["flip"])
        self.assertTrue(alert["mixed_source"])
        self.assertNotIn("same_source_points", alert)

    def test_same_book_move_behind_a_fallback_opener(self):
        # 2026-11-06 TOR @ MIL: DraftKings opener -7.5, FanDuel -7.5 -> -7.5 -> -4.5.
        history = [{"spread": -7.5, "source": "sbr_draftkings_open"},
                   {"spread": -7.5, "source": "sbr_fanduel"},
                   {"spread": -7.5, "source": "sbr_fanduel"},
                   {"spread": -4.5, "source": "sbr_fanduel"}]
        alert = line_move_alert(-7.5, -4.5, "away", "sbr_draftkings_open", "sbr_fanduel", history)
        self.assertTrue(alert["mixed_source"])
        self.assertEqual(alert["same_source_points"], 3.0)

    def test_same_book_points_show_a_book_difference(self):
        # Fanatics-style artifact: the current book never moved at all.
        history = [{"spread": -5.0, "source": "sbr_fanatics_open"},
                   {"spread": 1.5, "source": "sbr_fanduel"}]
        alert = line_move_alert(-5.0, 1.5, "home", "sbr_fanatics_open", "sbr_fanduel", history)
        self.assertEqual(alert["same_source_points"], 0.0)

    def test_same_book_points_only_when_sources_differ(self):
        history = [{"spread": 7.5, "source": "sbr_fanduel_open"},
                   {"spread": 3.5, "source": "sbr_fanduel"}]
        alert = line_move_alert(7.5, 3.5, "home", "sbr_fanduel_open", "sbr_fanduel", history)
        self.assertNotIn("same_source_points", alert)



class SpreadMoveAtsTally(unittest.TestCase):
    """FrozenRecord.spread_move_ats: late side of a >=1.5 same-book move at the frozen spread."""

    @staticmethod
    def _game(frozen, rows, ats_winner, source="sbr_fanduel"):
        return {"home_team": "H", "away_team": "A", "spread": frozen, "line_source": source,
                "odds_history": [{"spread": s, "source": src} for s, src in rows],
                "ats_winner": ats_winner, "actual_winner": "home", "pregame": {"locked": True}}

    def test_same_book_move_ignores_a_fallback_opener(self):
        from src.Utils.FrozenRecord import same_book_spread_move
        g = self._game(-8.5, [(-2.5, "sbr_draftkings_open"), (-7.5, "sbr_fanduel"), (-8.5, "sbr_fanduel")], "home")
        self.assertEqual(same_book_spread_move(g), -1.0)       # 6.0 across books, 1.0 of its own
        g = self._game(4.5, [(6.5, "sbr_fanduel_open"), (4.5, "sbr_fanduel")], "home")
        self.assertEqual(same_book_spread_move(g), -2.0)
        self.assertIsNone(same_book_spread_move(self._game(None, [(6.5, "sbr_fanduel_open")], "home")))
        self.assertIsNone(same_book_spread_move(self._game(4.5, [], "home")))

    def test_post_tip_row_from_another_book_is_not_the_opener(self):
        # 2026-12-26 POR @ WAS: frozen -5.5 never moved; a fetch after tip-off added an
        # in-game -8.5 from another book and flipped the top-level line_source.
        from src.Utils.FrozenRecord import same_book_spread_move, same_book_total_move
        g = {"spread": -5.5, "ou_value": 223.5, "line_source": "sbr_fanduel",
             "odds_history": [
                 {"fetched_at": "2026-12-26T07:28:05+00:00", "spread": -5.5, "ou": 223.5, "source": "espn_draftkings_open"},
                 {"fetched_at": "2026-12-26T08:30:54+00:00", "spread": -5.5, "ou": 223.5, "source": "espn_draftkings"},
                 {"fetched_at": "2026-12-26T22:06:20+00:00", "spread": -8.5, "ou": 221.5, "source": "sbr_fanduel"}],
             "pregame": {"locked": True, "line_source": "espn_draftkings",
                         "spread_last_fetched_at": "2026-12-26T08:30:54+00:00"}}
        self.assertEqual(same_book_spread_move(g), 0.0)
        self.assertEqual(same_book_total_move(g), 0.0)

    def test_locked_games_count_as_started_without_a_schedule(self):
        import json, tempfile
        from datetime import date
        from pathlib import Path
        from scripts.update_odds import locked_games
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "2026-12-26.json").write_text(json.dumps({"games": {
                "a": {"home_team": "H1", "away_team": "A1", "pregame": {"locked": True}},
                "b": {"home_team": "H2", "away_team": "A2", "pregame": {"locked": False}}}}))
            self.assertEqual(locked_games(date(2026, 12, 26), Path(tmp)), {("H1", "A1")})
            self.assertEqual(locked_games(date(2026, 12, 27), Path(tmp)), set())

    def test_tally_counts_late_side_fade_and_forward_sample(self):
        from src.Utils import FrozenRecord
        b = FrozenRecord._Bucket()
        fd = [(6.5, "sbr_fanduel_open")]
        b.add("2026-11-18", self._game(4.5, fd, "home"))                    # moved to away, home covered
        b.add("2026-11-18", self._game(8.5, fd, "home"))                    # moved to home, home covered
        b.add("2026-11-18", self._game(5.5, fd, "away"))                    # 1.0: below the bar
        b.add("2026-11-18", self._game(4.5, fd, None))                      # push: not counted
        b.add(FrozenRecord.FADE_FORWARD_FROM, self._game(3.5, fd, "home"))  # forward sample, late side lost
        out = b.summary()["spread_move_ats"]
        self.assertEqual((out["late_side"]["wins"], out["late_side"]["n"]), (1, 3))
        self.assertEqual((out["fade"]["wins"], out["fade"]["n"]), (2, 3))
        fwd = out["forward"]
        self.assertEqual((fwd["fade"]["wins"], fwd["fade"]["n"]), (1, 1))
        self.assertFalse(fwd["met"])
        self.assertEqual(out["rows"][0]["from"], 6.5)
        self.assertEqual(out["rows"][0]["late_side"], "away")


class TotalMoveOuTally(unittest.TestCase):
    """FrozenRecord.total_move_ou: side a >=3.0 same-book total move points at, at the frozen total."""

    @staticmethod
    def _game(frozen, rows, result, source="sbr_fanduel"):
        return {"home_team": "H", "away_team": "A", "ou_value": frozen, "line_source": source,
                "odds_history": [{"ou": o, "source": src} for o, src in rows],
                "actual_ou_result": result, "actual_winner": "home", "pregame": {"locked": True}}

    def test_same_book_total_move_ignores_a_fallback_opener(self):
        from src.Utils.FrozenRecord import same_book_total_move
        g = self._game(220.5, [(214.5, "sbr_draftkings_open"), (219.5, "sbr_fanduel")], "OVER")
        self.assertEqual(same_book_total_move(g), 1.0)
        g = self._game(210.5, [(213.5, "sbr_fanduel_open"), (210.5, "sbr_fanduel")], "UNDER")
        self.assertEqual(same_book_total_move(g), -3.0)
        self.assertIsNone(same_book_total_move(self._game(None, [(213.5, "sbr_fanduel_open")], "OVER")))
        self.assertIsNone(same_book_total_move(self._game(210.5, [], "OVER")))

    def test_tally_counts_move_side_and_forward_sample(self):
        from src.Utils import FrozenRecord
        b = FrozenRecord._Bucket()
        fd = [(220.5, "sbr_fanduel_open")]
        b.add("2026-11-18", self._game(216.5, fd, "UNDER"))                         # fell 4, under hit
        b.add("2026-11-18", self._game(223.5, fd, "UNDER"))                         # rose 3, over missed
        b.add("2026-11-18", self._game(218.5, fd, "UNDER"))                         # 2.0: below the bar
        b.add("2026-11-18", self._game(216.5, fd, None))                            # push: not counted
        b.add(FrozenRecord.TOTAL_MOVE_FORWARD_FROM, self._game(224.5, fd, "OVER"))  # forward sample, hit
        out = b.summary()["total_move_ou"]
        self.assertEqual((out["move_side"]["wins"], out["move_side"]["n"]), (2, 3))
        fwd = out["forward"]
        self.assertEqual((fwd["move_side"]["wins"], fwd["move_side"]["n"]), (1, 1))
        self.assertFalse(fwd["met"])
        self.assertEqual(out["rows"][0]["from"], 220.5)
        self.assertEqual(out["rows"][0]["move_side"], "UNDER")


class TestSourceChange(unittest.TestCase):
    def rows(self, *pairs):
        return [{"source": s, "ou": v, "spread": None} for s, v in pairs]

    def test_same_source_including_opener_tag_is_not_a_change(self):
        self.assertIsNone(source_change(self.rows(("sbr_fanduel_open", 230.5), ("sbr_fanduel", 231.5)), "ou"))
        self.assertIsNone(source_change([], "ou"))
        self.assertIsNone(source_change(self.rows(("sbr_fanduel", 230.5)), "spread"))

    def test_single_row_after_a_switch_has_no_measurable_move(self):
        # 2026-12-15 DEN @ POR: 230.5 -> 231.5 on one source, then 234.5 on another.
        got = source_change(self.rows(("sbr_fanduel_open", 230.5), ("sbr_fanduel", 231.5),
                                      ("espn_draftkings", 234.5)), "ou")
        self.assertEqual(got, {"points": None})

    def test_move_is_signed_and_counted_on_the_current_source_only(self):
        # 2026-12-15 SAS @ CLE: 225.5 -> 222.5 on the card, 223.5 -> 222.5 on one source.
        got = source_change(self.rows(("sbr_fanduel_open", 225.5), ("espn_draftkings", 223.5),
                                      ("espn_draftkings", 222.5)), "ou")
        self.assertEqual(got, {"points": -1.0})


if __name__ == "__main__":
    unittest.main()
