"""Do recent hot or cold shooting runs regress in a way the spread misses?

A team that made more threes / free throws than its own earlier rate over its last few
games has probably been lucky. If the line overreacts, such a team covers LESS often.

Fixed before looking at the results:
  * luck      points per game above expectation over the last ~5 or ~10 games:
              3 * (3PM - 3PA * earlier 3P%) and 1 * (FTM - FTA * earlier FT%)
  * features  home minus away, 2 windows x (three, ft, both) = 6 looks
  * target    Win_Margin - Spread (home-positive), regular season 2012-13 .. now
  * adoption  |z| >= 2.64 (0.05 / 6, two-sided) AND the same sign in both halves of the seasons
  * need      even then, betting the extreme fifth must clear 52.4% to be worth showing

Leak guard: a team's snapshot is used only if its GP is not above the number of games the
team had played before that date. Snapshots are per-game averages rounded to 0.1, so late
in a season the rebuilt totals carry about 2-3 makes of noise, which weakens (not biases) r.
Limit: opponents' shooting luck is not in these tables and is not tested.

Usage: PYTHONPATH=. python scripts/analyze_shooting_luck.py   (seconds, read-only)
"""
from __future__ import annotations

import math
import sqlite3
from bisect import bisect_left, bisect_right
from collections import defaultdict

import numpy as np

from src.Utils.OddsTables import canonical_team, load_season_odds

SEASONS = [f"{y}-{(y + 1) % 100:02d}" for y in range(2012, 2027)]
WINDOWS, Z_BAR, MIN_BASE = (5, 10), 2.64, 10


def snapshots(con, start: str, end: str) -> dict:
    out = defaultdict(list)
    days = [t for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name GLOB '20*' "
                                      "AND name BETWEEN ? AND ? ORDER BY name", (start, end))]
    for day in days:
        try:
            rows = con.execute(f'SELECT TEAM_NAME, GP, FG3M, FG3A, FTM, FTA FROM "{day}"').fetchall()
        except sqlite3.OperationalError:
            continue
        for team, *line in rows:
            if None not in line:
                out[canonical_team(team)].append((day, *map(float, line)))
    return out


def luck(snaps: list, day: str, played: int, window: int):
    """(three, ft) points per game above the earlier rate, or None."""
    usable = [s for s in snaps[:bisect_right(snaps, (day, math.inf))] if s[1] <= played]
    if not usable:
        return None
    now = usable[-1]
    base = next((s for s in reversed(usable) if s[1] <= now[1] - window), None)
    if base is None or base[1] < MIN_BASE or now[1] - base[1] > window + 3 or played - now[1] > 2:
        return None
    n = now[1] - base[1]
    made3, att3, madef, attf = (now[i] * now[1] - base[i] * base[1] for i in (2, 3, 4, 5))
    if min(base[3], base[5], att3, attf) <= 0:
        return None
    return 3 * (made3 - att3 * base[2] / base[3]) / n, (madef - attf * base[4] / base[5]) / n


def corr(x, y):
    r = float(np.corrcoef(x, y)[0, 1])
    return r, math.atanh(r) * math.sqrt(len(x) - 3)


def main() -> None:
    odds, stats = sqlite3.connect("Data/OddsData.sqlite"), sqlite3.connect("Data/TeamData.sqlite")
    rows = {w: [] for w in WINDOWS}
    for season in SEASONS:
        games = load_season_odds(odds, season)
        games = games[games["Points"] > 0]
        if games.empty:
            continue
        snaps = snapshots(stats, games["Date"].min(), games["Date"].max())
        dates = defaultdict(list)
        for g in games.itertuples():
            for team in (g.Home, g.Away):
                dates[canonical_team(team)].append(g.Date)
        for d in dates.values():
            d.sort()
        for g in games.dropna(subset=["Spread", "Win_Margin"]).itertuples():
            home, away = canonical_team(g.Home), canonical_team(g.Away)
            ph, pa = bisect_left(dates[home], g.Date), bisect_left(dates[away], g.Date)
            if max(ph, pa) >= 82:   # playoffs: the base tables hold regular-season games only
                continue
            for w in WINDOWS:
                h, a = luck(snaps[home], g.Date, ph, w), luck(snaps[away], g.Date, pa, w)
                if h and a:
                    rows[w].append((season, h[0] - a[0], h[1] - a[1], g.Win_Margin - g.Spread))
    for w in WINDOWS:
        season = np.array([r[0] for r in rows[w]])
        data = np.array([r[1:] for r in rows[w]], float)
        res = data[:, 2]
        used = sorted(set(season))
        first = np.isin(season, used[:len(used) // 2])
        print(f"\nlast ~{w} games: {len(res)} games, {used[0]}..{used[-1]} "
              f"({', '.join(f'{s} {(season == s).sum()}' for s in used)})")
        print(f"{'feature':8} {'sd pts':>7} {'r':>7} {'z':>6} {'1st half':>9} {'2nd half':>9} {'fade top/bottom 20%':>28}")
        for name, x in (("three", data[:, 0]), ("ft", data[:, 1]), ("both", data[:, 0] + data[:, 1])):
            r, z = corr(x, res)
            a, b = corr(x[first], res[first])[0], corr(x[~first], res[~first])[0]
            lo, hi = np.quantile(x, [0.2, 0.8])
            pick = np.where(x >= hi, -res, np.where(x <= lo, res, 0.0))
            win, loss = int((pick > 0).sum()), int((pick < 0).sum())
            p, n = win / (win + loss), win + loss
            verdict = "PASS" if abs(z) >= Z_BAR and a * b > 0 else "no"
            print(f"{name:8} {x.std():7.2f} {r:+7.3f} {z:+6.2f} {a:+9.3f} {b:+9.3f} "
                  f"{win:5d}-{loss:<5d} {100 * p:5.1f}% ±{196 * math.sqrt(p * (1 - p) / n):.1f}  {verdict}")


if __name__ == "__main__":
    main()
