"""cdn.nba.com static JSON: season schedule (game ids) and per-game boxscores.

Why this exists (2026-10-21): stats.nba.com `scoreboardv2` answered 500 for every
date of the 2026-27 opening week (and `boxscoresummaryv2` had been empty or 403 for
most of 2025-26: 1,259 games in referee_games with no officials), while
cdn.nba.com kept serving

  * https://cdn.nba.com/static/json/staticData/scheduleLeagueV2.json
    the whole current season (preseason + regular + play-in + playoffs) with
    gameId, teams, gameStatus (1 scheduled / 2 live / 3 final) and scores; ~7 MB,
    so it is fetched once per process and cached;
  * https://cdn.nba.com/static/json/liveData/boxscore/boxscore_<gameId>.json
    final score + the three officials for any game that has tipped off (403
    before tip-off), including last season's game ids.

Both need the full stats.nba.com header set plus Referer/Origin (a bare UA = 403).
"""
from __future__ import annotations

from datetime import date, datetime, timedelta

import requests

from src.Utils.tools import data_headers

NBA_CDN_HEADERS = {**data_headers, "Referer": "https://www.nba.com/", "Origin": "https://www.nba.com"}
SCHEDULE_URL = "https://cdn.nba.com/static/json/staticData/scheduleLeagueV2.json"
BOXSCORE_URL = "https://cdn.nba.com/static/json/liveData/boxscore/boxscore_{game_id}.json"

# gameId prefix: 001 preseason, 002 regular season, 003 all-star, 004 playoffs,
# 005 play-in, 006 NBA Cup final (counted as regular season by the league).
SEASON_GAME_PREFIXES = ("002", "004", "005", "006")

_schedule_cache: dict[str, list[dict]] | None = None


def normalize_team_name(name: str) -> str:
    return name.replace("Los Angeles Clippers", "LA Clippers")


def team_label(team: dict) -> str:
    city = team.get("teamCity") or ""
    name = team.get("teamName") or ""
    return normalize_team_name(f"{city} {name}".strip())


def is_season_game(game_id: str) -> bool:
    return str(game_id)[:3] in SEASON_GAME_PREFIXES


def _parse_schedule(payload: dict) -> dict[str, list[dict]]:
    """{YYYY-MM-DD: [game, ...]} keyed on the US (Eastern) game date."""
    out: dict[str, list[dict]] = {}
    for gd in (payload.get("leagueSchedule") or {}).get("gameDates") or []:
        raw = gd.get("gameDate") or ""
        try:
            key = datetime.strptime(raw[:10], "%m/%d/%Y").date().isoformat()
        except ValueError:
            continue
        out.setdefault(key, []).extend(gd.get("games") or [])
    return out


def fetch_schedule(timeout: int = 30, force: bool = False) -> dict[str, list[dict]]:
    """Season schedule keyed by ISO date; cached for the life of the process."""
    global _schedule_cache
    if _schedule_cache is not None and not force:
        return _schedule_cache
    r = requests.get(SCHEDULE_URL, headers=NBA_CDN_HEADERS, timeout=timeout)
    r.raise_for_status()
    _schedule_cache = _parse_schedule(r.json())
    return _schedule_cache


def games_for_date(d: date, season_only: bool = True) -> list[dict]:
    """Schedule entries for a US date, each summarised as

    {game_id, status (1/2/3), home, away (full names), home_id, away_id,
     home_score, away_score}. Preseason/all-star ids are dropped unless
    `season_only=False`.
    """
    games = []
    for g in fetch_schedule().get(d.isoformat(), []):
        gid = str(g.get("gameId") or "")
        if season_only and not is_season_game(gid):
            continue
        home = g.get("homeTeam") or {}
        away = g.get("awayTeam") or {}
        games.append({
            "game_id": gid,
            "status": g.get("gameStatus"),
            "home": team_label(home),
            "away": team_label(away),
            "home_id": home.get("teamId"),
            "away_id": away.get("teamId"),
            "home_score": home.get("score"),
            "away_score": away.get("score"),
            # Scheduled tip-off, e.g. "2026-10-24T22:00:00Z"; lets the pre-game
            # freeze lock a game by the clock instead of waiting to see a score.
            "tipoff_utc": g.get("gameDateTimeUTC"),
            "venue": venue_info(g),
        })
    return games


def venue_info(g: dict) -> dict | None:
    """{"neutral": True, "label_zh": "NBA 盃決賽", "arena": "Hinkle Fieldhouse, Indianapolis"}
    for a schedule entry played at a neutral site (isNeutral: the NBA Cup final,
    international games), else None. The models treat the listed home team as a
    real home team, so the card has to say when that is not the case."""
    if not g.get("isNeutral"):
        return None
    label = ""
    if "Cup" in str(g.get("gameLabel") or ""):
        label = "NBA 盃決賽" if str(g.get("gameSubLabel") or "").lower() == "championship" else "NBA 盃"
    arena = ", ".join(x for x in (g.get("arenaName"), g.get("arenaCity")) if x)
    return {"neutral": True, "label_zh": label, "arena": arena}


def tipoff_labels(tipoff_utc: str | None) -> dict:
    """{"tipoff_et": "19:00 ET", "tipoff_taipei": "11/07 08:00 台北"} for a schedule
    UTC stamp; {} when the stamp is missing or unparseable."""
    if not tipoff_utc:
        return {}
    from zoneinfo import ZoneInfo
    from src.Utils.tools import TAIPEI_TZ
    try:
        tip = datetime.fromisoformat(tipoff_utc.replace("Z", "+00:00"))
    except ValueError:
        return {}
    return {
        "tipoff_et": tip.astimezone(ZoneInfo("America/New_York")).strftime("%H:%M ET"),
        "tipoff_taipei": tip.astimezone(TAIPEI_TZ).strftime("%m/%d %H:%M 台北"),
    }


def unpriced_games(schedule_games: list[dict], priced_pairs) -> list[dict]:
    """Scheduled games that have not tipped off and have no line in the odds table.

    `schedule_games` is the games_for_date() output, `priced_pairs` the (home, away)
    names already stored. The odds board often opens in pieces (2026-11-04: 5 of 14
    at 14:09Z, 2026-11-06: 2 of 9), and a page built from the odds table alone shows
    the priced games as if they were the whole slate. Sorted by tip-off.
    """
    priced = set(priced_pairs)
    out = [
        g for g in schedule_games
        if g.get("status") not in (2, 3) and (g["home"], g["away"]) not in priced
    ]
    return sorted(out, key=lambda g: g.get("tipoff_utc") or "")


def upcoming_schedule(start: date, days: int = 7, skip_dates=()) -> list[dict]:
    """Scheduled, not-yet-started games for `start` and the `days` US dates after it:
    [{"date": "2026-12-11", "games": [games_for_date() rows sorted by tip-off]}, ...].

    Dates in `skip_dates` (ISO strings: days that already have a priced board and
    their own page) and dates without games are left out. The dated exports only
    exist once a line is posted, so without this the site shows nothing about the
    days ahead (2026-12-10: the 12/11 Cup final and the next six days were invisible).
    `start` itself is included: its board is only priced by the afternoon run, and
    until then the day's slate was listed nowhere (2026-12-25: the five Christmas
    games dropped off the site at Taipei midnight).
    """
    skip = set(skip_dates)
    out = []
    for offset in range(0, days + 1):
        d = start + timedelta(days=offset)
        if d.isoformat() in skip:
            continue
        games = [g for g in games_for_date(d) if g.get("status") not in (2, 3)]
        if games:
            out.append({
                "date": d.isoformat(),
                "games": sorted(games, key=lambda g: g.get("tipoff_utc") or ""),
            })
    return out


def fetch_boxscore(game_id: str, timeout: int = 30) -> dict | None:
    """Final-or-live boxscore summary, or None when the game has not tipped off
    (cdn answers 403 until then) or the request fails.

    {game_id, status, status_text, home, away, home_score, away_score,
     officials: [(person_id, name), ...]}
    """
    r = requests.get(BOXSCORE_URL.format(game_id=game_id), headers=NBA_CDN_HEADERS, timeout=timeout)
    if r.status_code == 403:
        return None
    r.raise_for_status()
    game = (r.json() or {}).get("game") or {}
    if not game:
        return None
    home = game.get("homeTeam") or {}
    away = game.get("awayTeam") or {}
    officials = [
        (o.get("personId"), o.get("name"))
        for o in game.get("officials") or []
        if o.get("name")
    ]
    return {
        "game_id": str(game.get("gameId") or game_id),
        "status": game.get("gameStatus"),
        "status_text": game.get("gameStatusText") or "",
        "home": team_label(home),
        "away": team_label(away),
        "home_score": home.get("score"),
        "away_score": away.get("score"),
        "officials": officials,
    }
