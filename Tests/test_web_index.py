"""The date page must render every exported day (web/app.py index + templates/index.html)."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def client():
    sys.path.insert(0, str(ROOT / "web"))
    cwd = os.getcwd()
    os.chdir(ROOT / "web")
    try:
        import app as web_app
        c = web_app.app.test_client()
        with c.session_transaction() as s:
            s["authenticated"] = True
        yield c
    finally:
        os.chdir(cwd)
        sys.path.remove(str(ROOT / "web"))


def test_snapshot_without_a_spread_does_not_break_the_page(client):
    # 2026-11-11 OKC @ POR has one line snapshot with no spread; min() over the
    # sparkline values raised and the whole date answered 500 until 2026-12-17.
    r = client.get("/?date=2026-11-11")
    assert r.status_code == 200
    assert "spread-sparkline" in r.get_data(as_text=True)


def test_closing_line_block_is_in_points_not_percent(client):
    html = client.get("/").get_data(as_text=True)
    start = html.index("跟收盤盤口比")
    row = html[start:start + 900]
    assert "分</span>" in row and "%</span>" not in row


def test_todays_unpriced_slate_is_listed_until_tipoff(client, tmp_path, monkeypatch):
    # Until 2026-12-25 only days strictly after today were kept, so the day's slate
    # was listed nowhere between Taipei midnight and the afternoon board build.
    import json
    from datetime import date, datetime, timedelta, timezone
    import app as web_app

    now = datetime.now(timezone.utc)
    iso = lambda dt: dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    today = date(2026, 12, 25)
    days = [
        {"date": "2026-12-24", "games": [{"home_team": "old", "tipoff_utc": iso(now + timedelta(hours=1))}]},
        {"date": "2026-12-25", "games": [{"home_team": "tipped", "tipoff_utc": iso(now - timedelta(hours=1))},
                                         {"home_team": "later", "tipoff_utc": iso(now + timedelta(hours=1))}]},
        {"date": "2026-12-26", "games": [{"home_team": "tomorrow", "tipoff_utc": iso(now - timedelta(hours=1))}]},
        {"date": "2026-12-27", "games": [{"home_team": "priced"}]},
    ]
    (tmp_path / "upcoming_schedule.json").write_text(json.dumps({"days": days}), encoding="utf-8")
    (tmp_path / "2026-12-27.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(web_app, "DATA_DIR", tmp_path)

    out = web_app.load_upcoming_schedule(today)
    assert [(d["date"], [g["home_team"] for g in d["games"]]) for d in out] == [
        ("2026-12-25", ["later"]), ("2026-12-26", ["tomorrow"])]


def test_finished_card_shows_the_real_closing_line(client, tmp_path, monkeypatch):
    # The lock tooltip called the game's own `closing` block the close, but that is the
    # last stored line: on 2026-12-26 POR @ WAS it was an in-game number.
    import json
    import app as web_app

    def game(home, away, **kw):
        return {"home_team": home, "away_team": away, "spread": -8.5, "ou_value": 227.5, "actual_winner": "away", **kw}
    closes = {"2026-12-29|Philadelphia 76ers|Sacramento Kings": {"spread": -10.5, "ou": 227.5},
              "2026-12-29|LA Clippers|Indiana Pacers": {"spread": 8.5, "ou": 220.5}}
    (tmp_path / "closing_lines.json").write_text(json.dumps({"games": closes}), encoding="utf-8")
    monkeypatch.setattr(web_app, "DATA_DIR", tmp_path)
    games = {"a": game("Sacramento Kings", "Philadelphia 76ers", closing={"spread": 3.5}),
             "b": game("Indiana Pacers", "Los Angeles Clippers", spread=8.5),
             "c": game("Sacramento Kings", "Philadelphia 76ers", actual_winner=None),
             "d": game("Denver Nuggets", "Utah Jazz")}
    web_app.attach_close_lines("2026-12-29", games)
    assert games["a"]["close_line"] == {"spread": -10.5, "ou": 227.5, "spread_shift": -2.0, "ou_shift": 0.0}
    assert games["b"]["close_line"]["spread_shift"] == 0.0
    assert "close_line" not in games["c"] and "close_line" not in games["d"]

    monkeypatch.undo()
    html = client.get("/?date=2026-12-29").get_data(as_text=True)
    assert html.count("close-line-row") == 9 and "收盤讓分" not in html


def test_bracket_page_shows_recomputed_playoff_rates(client):
    # Until 2026-12-31 the page hard-coded rates measured on unsigned spreads
    # (R2 G2 87.5%, "the strongest signal ever"); signed spreads give 66.0%.
    import json
    rates = json.loads((ROOT / "web/data/playoff_base_rates.json").read_text(encoding="utf-8"))
    html = client.get("/bracket").get_data(as_text=True)
    section = html[html.index("季後賽結構信號"):]
    for cell in rates["cells"].values():
        assert f'<span class="sr-wr">{cell["pct"]}%</span>' in section
        assert f'<span class="sr-wr">{cell["quoted_pct"]}%</span>' not in html
    assert "史上最強" not in html and "更正" in section


def test_bracket_page_renders_without_the_rates_file(client, monkeypatch):
    import app as web_app
    monkeypatch.setattr(web_app, "load_playoff_base_rates", lambda: None)
    assert client.get("/bracket").status_code == 200
