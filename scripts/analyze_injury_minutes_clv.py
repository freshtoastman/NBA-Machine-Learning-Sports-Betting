"""Do minutes-weighted absences known at the freeze predict where the line closes?

Counting absent players predicted nothing (2026-12-30), but a count treats a starter and
a two-way player alike. Here every listed player is weighted by the minutes he averaged in
the games BEFORE that date, so no later information enters.

Fixed before looking at the results:
  * target     closing spread - frozen spread (home-positive; > 0 = moved toward home)
  * status     缺陣 1.0, 可能缺陣 0.75, 存疑 0.5, 可能出賽 0.15 of the player's average minutes
  * features   (away minutes missing) - (home minutes missing), in four versions:
               all    every listed player
               new    only players who appeared in the team's previous game
               doubt  only players who are not yet ruled out
               pts    like "all" but weighted by points per game
  * adoption   |z| >= 2.5 over the season (four looks) AND same sign in both halves

"late" is a diagnostic, not a feature: regular rotation players (>= 15 min) who were not
ruled out at the freeze and then did not play. It uses the outcome, so it only says how
much of the move is late injury news, i.e. what a later snapshot would capture.

The first run left out 可能缺陣 (33 listings); the numbers in the review log include it.

Usage: PYTHONPATH=. python scripts/analyze_injury_minutes_clv.py
Player lines are cached in Data/player_games_2026-27.json (one request per new game).
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import requests

from src.Utils import ClosingLines
from src.Utils.nba_cdn import BOXSCORE_URL, NBA_CDN_HEADERS, games_for_date
from src.Utils.OddsTables import canonical_team

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web" / "data"
CACHE = ROOT / "Data" / "player_games_2026-27.json"
SEASON_START = date(2026, 10, 20)
WEIGHTS = {"缺陣": 1.0, "可能缺陣": 0.75, "存疑": 0.5, "可能出賽": 0.15}
WORKERS = 6


def norm(name: str) -> str:
    text = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    text = re.sub(r"[^a-z ]", "", text.replace("-", " "))
    return re.sub(r"\s+(jr|sr|ii|iii|iv)$", "", text.strip())


def minutes(iso: str) -> float:
    m = re.match(r"PT(\d+)M([\d.]+)S", iso or "")
    return int(m[1]) + float(m[2]) / 60 if m else 0.0


def fetch(game: dict) -> dict | None:
    r = requests.get(BOXSCORE_URL.format(game_id=game["game_id"]), headers=NBA_CDN_HEADERS, timeout=20)
    if r.status_code != 200:
        return None
    box = r.json()["game"]
    if box.get("gameStatus") != 3:
        return None
    out = {"date": game["date"], "teams": {}}
    for side, team in (("homeTeam", game["home"]), ("awayTeam", game["away"])):
        out["teams"][canonical_team(team)] = {
            norm(p["name"]): [round(minutes(p["statistics"].get("minutes")), 1), p["statistics"].get("points", 0)]
            for p in box[side]["players"]}
    return out


def player_games() -> list[dict]:
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    todo, day = [], SEASON_START
    while day < date.today():
        todo += [{**g, "date": day.isoformat()} for g in games_for_date(day)
                 if g["status"] == 3 and g["game_id"] not in cache]
        day += timedelta(days=1)
    failed = 0
    with ThreadPoolExecutor(WORKERS) as pool:
        for game, future in [(g, pool.submit(fetch, g)) for g in todo]:
            try:
                row = future.result()
            except (requests.RequestException, ValueError, KeyError):
                row = None
            if row:
                cache[game["game_id"]] = row
            else:
                failed += 1
    CACHE.write_text(json.dumps(cache))
    print(f"player lines: {len(cache)} games ({len(todo) - failed} new, {failed} failed)")
    return sorted(cache.values(), key=lambda g: g["date"])


def missing(listed: list[str], team: str, iso: str, games: list[dict], unmatched: list) -> dict:
    prior = [g["teams"][team] for g in games if team in g["teams"] and g["date"] < iso]
    seen: dict[str, list] = {}
    for g in prior:
        for name, line in g.items():
            if line[0] > 0:
                seen.setdefault(name, []).append(line)
    out = dict.fromkeys(("all", "new", "doubt", "pts", "late"), 0.0)
    status = {}
    for text in listed:
        m = re.match(r"(.+) \((.+)\)$", text)
        if not m:
            continue
        name, label = norm(m[1]), m[2]
        status[name] = label
        if label not in WEIGHTS or name not in seen:
            unmatched.append(f"{m[1]} ({label})")   # no game yet this season: nothing to weigh
            continue
        w, avg = WEIGHTS[label], np.mean(seen[name], axis=0)
        out["all"] += w * avg[0]
        out["pts"] += w * avg[1]
        if prior and prior[-1].get(name, [0])[0] > 0:
            out["new"] += w * avg[0]
        if label != "缺陣":
            out["doubt"] += w * avg[0]
    today = next((g["teams"][team] for g in games if g["date"] == iso and team in g["teams"]), None)
    if today is not None and prior:
        recent = {n for g in prior[-3:] for n, line in g.items() if line[0] > 0}
        for name in recent:
            avg = np.mean([x[0] for x in seen[name]])
            if avg >= 15 and status.get(name) != "缺陣" and today.get(name, [0])[0] == 0:
                out["late"] += avg
    return out


def corr(x, y) -> tuple[float, float]:
    if len(x) < 4 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan"), float("nan")
    r = float(np.corrcoef(x, y)[0, 1])
    return r, math.atanh(r) * math.sqrt(len(x) - 3)


def main() -> None:
    games, closes = player_games(), ClosingLines.load(WEB)
    rows, unmatched = [], []
    for path in sorted(WEB.glob("202[67]-*.json")):
        for g in json.loads(path.read_text(encoding="utf-8")).get("games", {}).values():
            block = g.get("pregame") or {}
            close = closes.get(ClosingLines.game_key(path.stem, g["home_team"], g["away_team"]))
            if "injuries_home" not in block or block.get("spread") is None or not close:
                continue
            home = missing(block["injuries_home"], canonical_team(g["home_team"]), path.stem, games, unmatched)
            away = missing(block["injuries_away"], canonical_team(g["away_team"]), path.stem, games, unmatched)
            margin = None
            if g.get("home_score") is not None:
                margin = g["home_score"] - g["away_score"] - block["spread"]
            rows.append({"date": path.stem, "move": close["spread"] - block["spread"], "margin": margin,
                         **{k: away[k] - home[k] for k in home}})
    half = len(rows) // 2
    move = np.array([r["move"] for r in rows], float)
    print(f"{len(rows)} games {rows[0]['date']}..{rows[-1]['date']}; listed players without a game yet: {len(unmatched)}")
    print(f"{'feature':8} {'season r':>9} {'z':>6} {'1st half':>9} {'2nd half':>9} {'r vs result':>12}")
    settled = [i for i, r in enumerate(rows) if r["margin"] is not None]
    for name in ("all", "new", "doubt", "pts", "late"):
        x = np.array([r[name] for r in rows], float)
        r, z = corr(x, move)
        a, b = corr(x[:half], move[:half])[0], corr(x[half:], move[half:])[0]
        res = corr(x[settled], np.array([rows[i]["margin"] for i in settled], float))[0]
        verdict = "" if name == "late" else ("  PASS" if abs(z) >= 2.5 and a * b > 0 else "  no")
        print(f"{name:8} {r:+9.3f} {z:+6.2f} {a:+9.3f} {b:+9.3f} {res:+12.3f}{verdict}")
    late = np.array([r["late"] for r in rows], float)
    for label, mask in (("no late scratch", late == 0), (">=20 min net late scratch", np.abs(late) >= 20)):
        if mask.any():
            print(f"{label}: n={mask.sum()}, mean |move| {np.abs(move[mask]).mean():.2f} pt")


if __name__ == "__main__":
    main()
