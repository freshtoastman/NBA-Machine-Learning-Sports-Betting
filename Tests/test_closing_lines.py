"""Closing lines (src/Utils/ClosingLines.py), the CLV block of the frozen record, and the
stored-final correction in scripts/patch_scores.py (all 2026-12-17)."""
import importlib.util
import json
import sqlite3
import sys
from datetime import date
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.Utils import ClosingLines as cl  # noqa: E402
from src.Utils import FrozenRecord  # noqa: E402


def _side(spread, ml):
    return {"close": {"pointSpread": {"american": spread}, "moneyLine": {"american": ml}}}


def _payload(home_spread="+2.5", provider="100"):
    return {"items": [{"provider": {"id": provider}, "homeTeamOdds": _side(home_spread, "+120"),
                       "awayTeamOdds": _side("-2.5", "-142"), "close": {"total": {"american": "217.5"}}}]}


def test_parse_close_is_home_positive():
    # 2026-12-16 SAS @ TOR closed TOR +2.5: stored like the season tables, away favoured = negative.
    assert cl.parse_close(_payload()) == {"spread": -2.5, "ou": 217.5, "ml_home": 120.0, "ml_away": -142.0}
    assert cl.parse_close(_payload(home_spread="PK"))["spread"] == 0.0


def test_parse_close_without_the_provider_or_a_close():
    assert cl.parse_close({"items": []}) is None
    assert cl.parse_close(_payload(provider="58")) is None
    assert cl.parse_close(_payload(home_spread=None)) is None


def test_clv_signs():
    assert cl.ats_clv("home", 3.5, 5.5) == 2.0     # laid 3.5, closed 5.5
    assert cl.ats_clv("away", 3.5, 5.5) == -2.0
    assert cl.ats_clv("away", 4.5, -2.5) == 7.0    # took SAS +4.5, closed SAS -2.5
    assert cl.ats_clv(None, 3.5, 5.5) is None
    assert cl.ou_clv("OVER", 220.5, 223.5) == 3.0
    assert cl.ou_clv("UNDER", 220.5, 223.5) == -3.0
    assert cl.ou_clv("OVER", 220.5, None) is None
    assert cl.ml_clv(0.70, 0.60, 0.65) == 5.0      # model above market, close moved up
    assert cl.ml_clv(0.50, 0.60, 0.65) == -5.0     # model below market, close moved up
    assert cl.ml_clv(0.60, 0.60, 0.65) is None     # no side to credit
    assert cl.ml_clv(0.70, None, 0.65) is None


def test_fetch_closes_takes_finished_games_once():
    def event(eid, home, away, completed):
        return {"id": eid, "competitions": [{
            "status": {"type": {"completed": completed}},
            "competitors": [{"homeAway": "home", "team": {"displayName": home}},
                            {"homeAway": "away", "team": {"displayName": away}}]}]}
    board = {"events": [event("1", "Toronto Raptors", "San Antonio Spurs", True),
                        event("2", "Denver Nuggets", "Atlanta Hawks", False),
                        event("3", "Boston Celtics", "Washington Wizards", True)]}
    asked = []

    def fake(_session, url, **_params):
        if "scoreboard" in url:
            return board
        asked.append(url)
        return _payload()

    d = date(2026, 12, 16)
    have = {cl.game_key("2026-12-16", "Boston Celtics", "Washington Wizards")}
    with mock.patch.object(cl, "_espn_json", fake):
        out = cl.fetch_closes(d, skip=have)
    assert list(out) == [cl.game_key("2026-12-16", "Toronto Raptors", "San Antonio Spurs")]
    assert len(asked) == 1


def _game(home, away, **kw):
    return {"home_team": home, "away_team": away, "pregame": {"locked": True}, "winner": "home",
            "actual_winner": "home", "ats_model_pick": "away", "ats_winner": "away", "spread": 4.5,
            "ou_pick": "OVER", "ou_value": 217.5, "actual_ou_result": "UNDER", **kw}


def test_record_reports_clv_only_for_games_with_a_close(tmp_path):
    games = {"a": _game("Toronto Raptors", "San Antonio Spurs"),
             "b": _game("Denver Nuggets", "Atlanta Hawks")}
    (tmp_path / "2026-12-16.json").write_text(json.dumps({"games": games}))
    cl.save(tmp_path, {cl.game_key("2026-12-16", "Toronto Raptors", "San Antonio Spurs"): cl.parse_close(_payload())})
    rec = FrozenRecord.collect(tmp_path)
    assert rec["graded_games"] == 2 and rec["ats_model"]["wins"] == 2   # grading untouched
    assert rec["clv"]["ats_model"]["n"] == 1
    assert rec["clv"]["ats_model"]["mean"] == 7.0
    assert rec["clv"]["big_swings"] == 1
    assert rec["clv"]["ou"]["same"] == 1


def test_record_without_a_closing_file(tmp_path):
    (tmp_path / "2026-12-16.json").write_text(json.dumps({"games": {"a": _game("Toronto Raptors", "San Antonio Spurs")}}))
    assert FrozenRecord.collect(tmp_path)["clv"]["ats_model"]["n"] == 0


def _patch_scores():
    spec = importlib.util.spec_from_file_location("patch_scores_cl", ROOT / "scripts" / "patch_scores.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.SEASON_TABLE = "2026-27"
    return mod


def test_reconcile_corrects_a_score_stored_before_the_end():
    ps = _patch_scores()
    con = sqlite3.connect(":memory:")
    con.execute('CREATE TABLE "2026-27" (Date, Home, Away, Points INTEGER, Win_Margin INTEGER)')
    con.executemany('INSERT INTO "2026-27" VALUES (?,?,?,?,?)', [
        ("2026-11-11", "Houston Rockets", "Golden State Warriors", 220, 10),
        ("2026-11-11", "Utah Jazz", "Orlando Magic", 231, -15),
        ("2026-11-12", "Denver Nuggets", "Atlanta Hawks", 0, 0)])

    def g(home, away, hs, aws, status=3):
        return {"gameStatus": status, "gameId": "0022600225",
                "homeTeam": {"teamCity": home[0], "teamName": home[1], "score": hs},
                "awayTeam": {"teamCity": away[0], "teamName": away[1], "score": aws}}
    schedule = {"2026-11-11": [g(("Houston", "Rockets"), ("Golden State", "Warriors"), 115, 108),
                               g(("Utah", "Jazz"), ("Orlando", "Magic"), 108, 123)],
                "2026-11-12": [g(("Denver", "Nuggets"), ("Atlanta", "Hawks"), 50, 48, status=2)]}
    assert ps.reconcile_finals(con, schedule) == 1
    assert con.execute('SELECT Points, Win_Margin FROM "2026-27" ORDER BY Date, Home').fetchall() == [
        (223, 7), (231, -15), (0, 0)]
    assert ps.reconcile_finals(con, schedule) == 0


def test_record_reports_moneyline_clv(tmp_path):
    key = cl.game_key("2026-12-16", "Toronto Raptors", "San Antonio Spurs")
    games = {"a": _game("Toronto Raptors", "San Antonio Spurs", home_confidence=70.0,
                        home_team_odds=-150, away_team_odds=130, ml_shadow_value=True),
             "b": _game("Denver Nuggets", "Atlanta Hawks", home_confidence=40.0,
                        home_team_odds=-150, away_team_odds=130)}
    (tmp_path / "2026-12-16.json").write_text(json.dumps({"games": games}))
    cl.save(tmp_path, {
        key: {"spread": 4.5, "ou": 217.5, "ml_home": -200, "ml_away": 170},
        cl.game_key("2026-12-16", "Denver Nuggets", "Atlanta Hawks"):
            {"spread": 4.5, "ou": 217.5, "ml_home": -200, "ml_away": 170}})
    clv = FrozenRecord.collect(tmp_path)["clv"]
    # Same market move in both games: toward the model in "a", away from it in "b".
    assert clv["ml_model"]["n"] == 2 and clv["ml_model"]["mean"] == 0.0
    assert clv["ml_model"]["beat"] == 1 and clv["ml_model"]["lost"] == 1
    assert clv["ml_shadow_value"]["n"] == 1 and clv["ml_shadow_value"]["mean"] > 0
