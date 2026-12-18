"""Real closing lines, and how the frozen picks compare with them (CLV).

Why this exists (2026-12-17): the pre-game freeze takes the 06:00 Taipei line, which is
17:00 ET — two to five hours before tip-off. 2026-12-16 SAS @ TOR froze at TOR -4.5 and
closed SAS -2.5. The odds_history table has nothing after the freeze, so neither the
swing nor the question "did the pick beat the closing number?" was visible.

ESPN's per-event odds endpoint keeps the opening and closing line of finished games for
the whole season. Each game is fetched once and kept in web/data/closing_lines.json.

Closing-line value (CLV) is a far less noisy edge test than wins and losses: a pick whose
number is on average no better than the close has no demonstrated information advantage,
whatever its short-run record. It assumes the close is roughly efficient, so it is
evidence, not proof. Most frozen lines come from another book than the close, which adds
noise per game (both directions) but no known systematic tilt.

Nothing here changes grading: results are still settled at the frozen line.
"""
from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path

import requests

from src.Utils.odds_sources import ESPN_ODDS, ESPN_SCOREBOARD, _espn_json
from src.Utils.OddsTables import canonical_team

FILE_NAME = "closing_lines.json"
PROVIDER_ID = "100"   # the same provider odds_sources prefers for its fallback line
BIG_SWING_POINTS = 3.0


def game_key(iso: str, home: str, away: str) -> str:
    return f"{iso}|{canonical_team(away)}|{canonical_team(home)}"


def _american(value, even: float):
    """'+2.5' -> 2.5, 'o224.5' -> 224.5; 'EVEN'/'PK' -> ``even``; None when absent."""
    if value in (None, ""):
        return None
    text = str(value).strip().lstrip("ouOU")
    if str(value).strip().upper() in ("EVEN", "EV", "PK", "PICK"):
        return even
    try:
        return float(text)
    except ValueError:
        return None


def parse_close(odds_payload: dict) -> dict | None:
    """{spread, ou, ml_home, ml_away} of the closing line, spread home-positive like the
    season tables (> 0 = home favoured). None when the provider has no closing spread."""
    item = next((i for i in odds_payload.get("items") or []
                 if str((i.get("provider") or {}).get("id")) == PROVIDER_ID), None)
    if item is None:
        return None
    home = (item.get("homeTeamOdds") or {}).get("close") or {}
    away = (item.get("awayTeamOdds") or {}).get("close") or {}
    spread = _american((home.get("pointSpread") or {}).get("american"), 0.0)
    if spread is None:
        return None
    total = ((item.get("close") or {}).get("total") or {}).get("american")
    return {
        "spread": -spread if spread else 0.0,
        "ou": _american(total, None),
        "ml_home": _american((home.get("moneyLine") or {}).get("american"), 100.0),
        "ml_away": _american((away.get("moneyLine") or {}).get("american"), 100.0),
    }


def load(data_dir: Path) -> dict[str, dict]:
    try:
        return json.loads((data_dir / FILE_NAME).read_text(encoding="utf-8")).get("games") or {}
    except (OSError, ValueError):
        return {}


def save(data_dir: Path, games: dict[str, dict]) -> None:
    body = ",\n".join(f"  {json.dumps(k, ensure_ascii=False)}: {json.dumps(games[k])}" for k in sorted(games))
    (data_dir / FILE_NAME).write_text('{"games": {\n' + body + "\n}}\n", encoding="utf-8")


def fetch_closes(target: date, skip=(), session: requests.Session | None = None) -> dict[str, dict]:
    """Closing lines of the finished games on a US date whose key is not in ``skip``."""
    session = session or requests.Session()
    board = _espn_json(session, ESPN_SCOREBOARD, dates=target.strftime("%Y%m%d"), limit=50)
    out = {}
    for event in board.get("events") or []:
        comp = (event.get("competitions") or [{}])[0]
        status = ((comp.get("status") or event.get("status") or {}).get("type") or {})
        sides = {c.get("homeAway"): c for c in comp.get("competitors") or []}
        if not status.get("completed") or "home" not in sides or "away" not in sides:
            continue
        key = game_key(target.isoformat(), sides["home"]["team"]["displayName"],
                       sides["away"]["team"]["displayName"])
        if key in skip:
            continue
        try:
            close = parse_close(_espn_json(session, ESPN_ODDS.format(eid=event["id"])))
        except requests.RequestException:
            continue   # picked up by the next run
        if close:
            out[key] = close
    return out


def mean_ci(values: list[float], digits: int = 2) -> dict:
    """Mean with a normal 95% CI, plus how often the pick beat / lost to the close."""
    n = len(values)
    out = {"n": n, "mean": None, "ci95": [None, None],
           "beat": sum(v > 0 for v in values), "lost": sum(v < 0 for v in values),
           "same": sum(v == 0 for v in values)}
    if n:
        mean = sum(values) / n
        out["mean"] = round(mean, digits)
        if n > 1:
            se = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1) / n)
            out["ci95"] = [round(mean - 1.96 * se, digits), round(mean + 1.96 * se, digits)]
    return out


def ats_clv(pick: str | None, frozen, close) -> float | None:
    """Points by which the frozen number beats the close for ``pick``. Both spreads are
    home-positive: backing the home side at 3.5 when it closes 5.5 is +2.0."""
    if pick not in ("home", "away") or frozen is None or close is None:
        return None
    gain = float(close) - float(frozen)
    return round(gain if pick == "home" else -gain, 1)


def ou_clv(pick: str | None, frozen, close) -> float | None:
    if pick not in ("OVER", "UNDER") or frozen is None or close is None:
        return None
    gain = float(close) - float(frozen)
    return round(gain if pick == "OVER" else -gain, 1)


def ml_clv(model_home_prob, frozen_home_prob, close_home_prob) -> float | None:
    """Percentage points the vig-free market probability moved, between the freeze and
    the close, toward the team the model rated above the frozen market. Positive means
    the market later agreed with the model; a model with real information averages > 0."""
    if model_home_prob is None or frozen_home_prob is None or close_home_prob is None:
        return None
    edge = float(model_home_prob) - float(frozen_home_prob)
    if edge == 0:
        return None
    move = 100.0 * (float(close_home_prob) - float(frozen_home_prob))
    return round(move if edge > 0 else -move, 2)
