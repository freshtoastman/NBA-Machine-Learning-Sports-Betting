"""Grade the frozen pre-game predictions in web/data/YYYY-MM-DD.json.

Only games whose ``pregame`` block is locked (src/Utils/PregameFreeze.py) are
counted: that block is the last prediction shown before tip-off, and the game's
result fields were graded against the frozen spread / total / moneyline. This
is the record the re-open bars in config.toml ([ats-policy] / [ml-value-policy])
are measured against, so the numbers here are the only "live record" the
frontend may quote.

    python3 scripts/frozen_record.py            # prints + writes web/data/frozen_record.json
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import date
from pathlib import Path

from src.Utils import ClosingLines, Policy


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(100 * (c - h), 1), round(100 * (c + h), 1)


def rec(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"wins": k, "losses": n - k, "n": n,
            "hit_rate": round(100 * k / n, 1) if n else None, "ci95": [lo, hi]}


def american_profit(odds, won: bool) -> float | None:
    """Flat 1-unit stake profit at American odds; None if the odds are missing."""
    if odds in (None, 0):
        return None
    try:
        odds = float(odds)
    except (TypeError, ValueError):
        return None
    if not won:
        return -1.0
    return odds / 100.0 if odds > 0 else 100.0 / abs(odds)


def roi(returns: list[float]) -> dict:
    n = len(returns)
    if n == 0:
        return {"n": 0, "roi_pct": None, "ci95": [None, None], "wins": 0, "losses": 0}
    mean = sum(returns) / n
    var = sum((r - mean) ** 2 for r in returns) / (n - 1) if n > 1 else 0.0
    se = math.sqrt(var / n) if n > 1 else None
    lo = round(100 * (mean - 1.96 * se), 1) if se is not None else None
    hi = round(100 * (mean + 1.96 * se), 1) if se is not None else None
    return {"n": n, "roi_pct": round(100 * mean, 1), "ci95": [lo, hi],
            "wins": sum(1 for r in returns if r > 0), "losses": sum(1 for r in returns if r < 0)}


def fair_home_prob(home_odds, away_odds) -> float | None:
    """Market probability of a home win with the vig removed (None if a price is missing)."""
    def implied(o):
        o = float(o)
        return -o / (-o + 100.0) if o < 0 else 100.0 / (o + 100.0)
    try:
        ph, pa = implied(home_odds), implied(away_odds)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return ph / (ph + pa) if ph + pa > 0 else None


def _log_loss(p: float, y: int) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return -(y * math.log(p) + (1 - y) * math.log(1 - p))


LINE_MOVE_POINTS = 1.0   # frozen spread vs opener, in points, to count as "moved"
# Spread-move ATS tally: the frozen spread vs the SAME book's first odds_history row.
# Through 2026-11-19 following the late side covered about one time in three, so the
# opposite ("fade") looks good in sample -- but that reading was found after the fact
# (the original hypothesis was "follow the steam"). Moves from FADE_FORWARD_FROM on
# are tallied separately as the only out-of-sample evidence; nothing is a pick until
# that forward sample alone reaches FADE_FORWARD_MIN with a CI lower bound > 52.4%.
SPREAD_MOVE_ATS_POINTS = 1.5
FADE_FORWARD_FROM = "2026-11-20"
FADE_FORWARD_MIN = 50
# Total-move O/U tally: the frozen total vs the SAME book's first odds_history total.
# A 2026-12-11 look-back over 339 graded games found that when the total moved >= 3
# points, the side the move pointed at (OVER if it rose, UNDER if it fell) won 43-25 at
# the frozen total (same-book rows only, as tallied below: 34-21). That was one of several slices tried
# after the fact, exactly like the spread fade above, so it is NOT a signal. Moves from
# TOTAL_MOVE_FORWARD_FROM on are counted separately; nothing is shown as a pick unless
# that forward sample alone reaches TOTAL_MOVE_FORWARD_MIN with a CI lower bound > 52.4%.
TOTAL_MOVE_OU_POINTS = 3.0
TOTAL_MOVE_FORWARD_FROM = "2026-12-11"
TOTAL_MOVE_FORWARD_MIN = 50


def season_of(iso: str) -> str:
    d = date.fromisoformat(iso[:10])
    y = d.year if d.month >= 10 else d.year - 1
    return f"{y}-{(y + 1) % 100:02d}"


def _book(source) -> str | None:
    if not source:
        return None
    return source[:-5] if source.endswith("_open") else source


def _frozen_line_history(g: dict, key: str) -> tuple[list, str | None]:
    """odds_history rows usable as the frozen line's own opener, and the frozen
    line's book. The book and the cut-off come from the pregame block, not the
    top-level export: a fetch after tip-off (2026-12-26 POR @ WAS, schedule
    unreachable so the tipped-already guard was empty) appends an in-game row from
    another book and flips the top-level `line_source`, which made that row the
    "opener" and a 3-point move out of a line that never moved."""
    pre = g.get("pregame") or {}
    rows = [r for r in (g.get("odds_history") or []) if isinstance(r, dict) and r.get(key) is not None]
    cutoff = pre.get("spread_last_fetched_at")
    if cutoff:
        kept = [r for r in rows if not r.get("fetched_at") or str(r["fetched_at"]) <= str(cutoff)]
        rows = kept or rows
    book = _book(pre.get("line_source") or g.get("line_source") or (rows[-1].get("source") if rows else None))
    return rows, book


def same_book_spread_move(g: dict) -> float | None:
    """Frozen spread minus the first odds_history spread from the same book
    (home-positive: > 0 = the line moved toward the home side). None when the
    game has no frozen spread or no row from the book the frozen line came from,
    so a fallback-book opener never counts as a move."""
    frozen = g.get("spread")
    rows, book = _frozen_line_history(g, "spread")
    if frozen is None or not rows:
        return None
    for r in rows:
        if _book(r.get("source")) == book:
            try:
                return round(float(frozen) - float(r["spread"]), 1)
            except (TypeError, ValueError):
                return None
    return None


def _is_locked(g: dict) -> bool:
    return bool((g.get("pregame") or {}).get("locked"))


def _graded(g: dict) -> bool:
    return g.get("actual_winner") in ("home", "away")


def _has_prediction(g: dict) -> bool:
    """False for odds-only stubs: opening week before all 30 teams have season
    stats (or a feature gap) exports the lines without any model output. Such a
    game can be frozen and settled, but there is nothing to grade."""
    return (g.get("winner") in ("home", "away")
            or g.get("ats_model_pick") in ("home", "away")
            or g.get("ou_pick") in ("OVER", "UNDER"))


def same_book_total_move(g: dict) -> float | None:
    """Frozen total minus the first odds_history total from the same book (> 0 = the
    total rose). None without a frozen total or a row from the frozen line's book."""
    frozen = g.get("ou_value")
    rows, book = _frozen_line_history(g, "ou")
    if frozen is None or not rows:
        return None
    for r in rows:
        if _book(r.get("source")) == book:
            try:
                return round(float(frozen) - float(r["ou"]), 1)
            except (TypeError, ValueError):
                return None
    return None


class _Bucket:
    def __init__(self):
        self.frozen = 0
        self.graded = 0
        self.settled_without_prediction = 0
        self.ml = [0, 0]
        self.ou = [0, 0]
        self.ats = [0, 0]
        self.ats_shadow = [0, 0]
        self.ats_shadow_rows = []
        self.ml_shadow_returns = []
        self.ml_golden_returns = []
        self.playoff_best = [0, 0]
        self.dates = set()
        # Market baseline on the same graded games: is the model worth more than
        # "take the favourite"? (frozen moneyline, vig removed)
        self.favorite = [0, 0]
        self.disagree = [0, 0]          # model pick != favourite: how often the model is right
        self.prob_n = 0
        self.ll_model = self.ll_market = self.brier_model = self.brier_market = 0.0
        # Model ML record by where the spread went between the opener and the frozen line.
        self.ml_by_move = {"toward": [0, 0], "flat": [0, 0], "against": [0, 0]}
        # Late side of a >= SPREAD_MOVE_ATS_POINTS same-book move, graded at the frozen spread.
        self.move_late = [0, 0]
        self.move_late_forward = [0, 0]
        self.move_rows = []
        # Side a >= TOTAL_MOVE_OU_POINTS same-book total move points at, graded at the frozen total.
        self.total_move = [0, 0]
        self.total_move_forward = [0, 0]
        self.total_move_rows = []
        # Closing-line value of the model's picks (src/Utils/ClosingLines.py).
        self.clv_ats = []
        self.clv_ou = []
        self.clv_ml = []
        self.clv_ml_shadow = []
        self.clv_swings = 0

    def _add_clv(self, g: dict, close: dict):
        ats = ClosingLines.ats_clv(g.get("ats_model_pick"), g.get("spread"), close.get("spread"))
        ou = ClosingLines.ou_clv(g.get("ou_pick"), g.get("ou_value"), close.get("ou"))
        if ats is not None:
            self.clv_ats.append(ats)
            self.clv_swings += abs(ats) >= ClosingLines.BIG_SWING_POINTS
        if ou is not None:
            self.clv_ou.append(ou)
        conf = g.get("home_confidence")
        ml = ClosingLines.ml_clv(
            conf / 100.0 if isinstance(conf, (int, float)) else None,
            fair_home_prob(g.get("home_team_odds"), g.get("away_team_odds")),
            fair_home_prob(close.get("ml_home"), close.get("ml_away")))
        if ml is not None:
            self.clv_ml.append(ml)
            if g.get("ml_shadow_value"):
                self.clv_ml_shadow.append(ml)

    def _add_total_move(self, iso: str, g: dict):
        res = g.get("actual_ou_result")
        move = same_book_total_move(g)
        if res not in ("OVER", "UNDER") or move is None or abs(move) < TOTAL_MOVE_OU_POINTS:
            return
        side = "OVER" if move > 0 else "UNDER"
        hit = side == res
        self.total_move[0] += hit
        self.total_move[1] += 1
        if iso >= TOTAL_MOVE_FORWARD_FROM:
            self.total_move_forward[0] += hit
            self.total_move_forward[1] += 1
        self.total_move_rows.append({"date": iso, "game": f"{g.get('away_team')} @ {g.get('home_team')}",
                                     "from": round(float(g["ou_value"]) - move, 1), "to": g["ou_value"],
                                     "move_side": side, "move_side_hit": hit})

    def _total_move_ou(self) -> dict:
        fwd = rec(*self.total_move_forward)
        floor = 52.4
        lo = fwd["ci95"][0]
        return {"min_points": TOTAL_MOVE_OU_POINTS,
                "move_side": rec(*self.total_move),
                "forward": {"from": TOTAL_MOVE_FORWARD_FROM, "min_moves": TOTAL_MOVE_FORWARD_MIN,
                            "ci_lower_pct": floor, "move_side": fwd,
                            "met": bool(fwd["n"] >= TOTAL_MOVE_FORWARD_MIN and lo is not None and lo > floor)},
                "rows": self.total_move_rows[-80:]}

    def _add_spread_move(self, iso: str, g: dict):
        atsw = g.get("ats_winner")
        move = same_book_spread_move(g)
        if atsw not in ("home", "away") or move is None or abs(move) < SPREAD_MOVE_ATS_POINTS:
            return
        late = "home" if move > 0 else "away"
        hit = late == atsw
        self.move_late[0] += hit
        self.move_late[1] += 1
        if iso >= FADE_FORWARD_FROM:
            self.move_late_forward[0] += hit
            self.move_late_forward[1] += 1
        self.move_rows.append({"date": iso, "game": f"{g.get('away_team')} @ {g.get('home_team')}",
                               "from": round(float(g["spread"]) - move, 1), "to": g["spread"],
                               "late_side": late, "late_side_covered": hit})

    def _spread_move_ats(self) -> dict:
        def both(pair):
            w, n = pair
            return {"late_side": rec(w, n), "fade": rec(n - w, n)}
        fwd = both(self.move_late_forward)
        ats_floor = 52.4
        lo = fwd["fade"]["ci95"][0]
        return {"min_points": SPREAD_MOVE_ATS_POINTS,
                **both(self.move_late),
                "forward": {"from": FADE_FORWARD_FROM, "min_moves": FADE_FORWARD_MIN,
                            "ci_lower_pct": ats_floor, **fwd,
                            "met": bool(fwd["fade"]["n"] >= FADE_FORWARD_MIN and lo is not None and lo > ats_floor)},
                "rows": self.move_rows[-80:]}

    def add(self, iso: str, g: dict, close: dict | None = None):
        self.frozen += 1
        self.dates.add(iso)
        if not _graded(g):
            return
        self._add_spread_move(iso, g)   # needs lines + a final only, so opening-week stubs count
        self._add_total_move(iso, g)
        if not _has_prediction(g):
            self.settled_without_prediction += 1
            return
        self.graded += 1
        if close:
            self._add_clv(g, close)
        aw = g["actual_winner"]
        if g.get("winner") in ("home", "away"):
            self.ml[0] += g["winner"] == aw
            self.ml[1] += 1
            self._add_market_baseline(g, aw)
        if g.get("ou_pick") in ("OVER", "UNDER") and g.get("actual_ou_result") in ("OVER", "UNDER"):
            self.ou[0] += g["ou_pick"] == g["actual_ou_result"]
            self.ou[1] += 1
        atsw = g.get("ats_winner")
        pick = g.get("ats_model_pick")
        if pick in ("home", "away") and atsw in ("home", "away"):
            hit = pick == atsw
            self.ats[0] += hit
            self.ats[1] += 1
            if g.get("ats_shadow_value"):
                self.ats_shadow[0] += hit
                self.ats_shadow[1] += 1
                self.ats_shadow_rows.append({"date": iso, "game": f"{g.get('away_team')} @ {g.get('home_team')}",
                                             "pick": pick, "spread": g.get("spread"), "hit": hit})
            bs = g.get("playoff_ats_best_side")
            if g.get("is_playoff") and bs in ("home", "away") and g.get("playoff_ats_best_tier") in ("GOLD", "SILVER"):
                self.playoff_best[0] += bs == atsw
                self.playoff_best[1] += 1
        side = g.get("value_side")
        if side in ("home", "away"):
            odds = g.get("home_team_odds") if side == "home" else g.get("away_team_odds")
            profit = american_profit(odds, side == aw)
            if profit is not None:
                if g.get("ml_shadow_value"):
                    self.ml_shadow_returns.append(profit)
                if g.get("ml_shadow_golden"):
                    self.ml_golden_returns.append(profit)

    def _add_market_baseline(self, g: dict, aw: str):
        hit = g["winner"] == aw
        first, frozen = g.get("spread_first"), g.get("spread")
        if first is not None and frozen is not None:
            toward = (frozen - first) if g["winner"] == "home" else (first - frozen)
            key = "toward" if toward >= LINE_MOVE_POINTS else "against" if toward <= -LINE_MOVE_POINTS else "flat"
            self.ml_by_move[key][0] += hit
            self.ml_by_move[key][1] += 1
        fair = fair_home_prob(g.get("home_team_odds"), g.get("away_team_odds"))
        if fair is None:
            return
        if fair != 0.5:
            fav = "home" if fair > 0.5 else "away"
            self.favorite[0] += fav == aw
            self.favorite[1] += 1
            if fav != g["winner"]:
                self.disagree[0] += hit
                self.disagree[1] += 1
        conf = g.get("home_confidence")
        if conf is None:
            return
        y, p = int(aw == "home"), float(conf) / 100.0
        self.prob_n += 1
        self.ll_model += _log_loss(p, y)
        self.ll_market += _log_loss(fair, y)
        self.brier_model += (p - y) ** 2
        self.brier_market += (fair - y) ** 2

    def _market_baseline(self) -> dict:
        n = self.prob_n
        avg = lambda total: round(total / n, 4) if n else None
        return {
            "favorite": rec(*self.favorite),
            "model_when_disagreeing": rec(*self.disagree),
            "n_prob": n,
            "logloss_model": avg(self.ll_model),
            "logloss_market": avg(self.ll_market),
            "brier_model": avg(self.brier_model),
            "brier_market": avg(self.brier_market),
        }

    def summary(self) -> dict:
        return {
            "frozen_games": self.frozen,
            "graded_games": self.graded,
            "settled_without_prediction": self.settled_without_prediction,
            "game_dates": len(self.dates),
            "ml": rec(*self.ml),
            "ou": rec(*self.ou),
            "ats_model": rec(*self.ats),
            "ats_shadow_value": rec(*self.ats_shadow),
            "ml_shadow_value_roi": roi(self.ml_shadow_returns),
            "ml_shadow_golden_roi": roi(self.ml_golden_returns),
            "playoff_best_gold_silver": rec(*self.playoff_best),
            "market_baseline": self._market_baseline(),
            "ml_by_line_move": {"min_points": LINE_MOVE_POINTS,
                                **{k: rec(*v) for k, v in self.ml_by_move.items()}},
            "spread_move_ats": self._spread_move_ats(),
            "total_move_ou": self._total_move_ou(),
            "clv": {"ats_model": ClosingLines.mean_ci(self.clv_ats),
                    "ou": ClosingLines.mean_ci(self.clv_ou),
                    "ml_model": ClosingLines.mean_ci(self.clv_ml),
                    "ml_shadow_value": ClosingLines.mean_ci(self.clv_ml_shadow),
                    "big_swing_points": ClosingLines.BIG_SWING_POINTS,
                    "big_swings": self.clv_swings},
        }


def collect(data_dir: Path, since: str | None = None) -> dict:
    """Walk every daily file and grade the locked pre-game predictions."""
    buckets: dict[str, _Bucket] = defaultdict(_Bucket)
    overall = _Bucket()
    closes = ClosingLines.load(data_dir)
    missing = []   # games that started before any pre-game export existed
    unfrozen = 0   # pre-game (not yet started) games
    legacy = 0     # finished games exported before the freeze existed (no block)
    for jf in sorted(data_dir.glob("????-??-??.json")):
        iso = jf.name[:10]
        if since and iso < since:
            continue
        try:
            games = json.loads(jf.read_text(encoding="utf-8")).get("games") or {}
        except Exception:
            continue
        for key, g in games.items():
            if not isinstance(g, dict):
                continue
            if _is_locked(g):
                close = closes.get(ClosingLines.game_key(iso, g.get("home_team") or "", g.get("away_team") or ""))
                buckets[season_of(iso)].add(iso, g, close)
                overall.add(iso, g, close)
            elif g.get("pregame_missing"):
                missing.append({"date": iso, "game": key})
            elif g.get("pregame"):
                unfrozen += 1
            elif _graded(g):
                legacy += 1
    ats_pol = Policy.ats_policy()
    ml_pol = Policy.ml_value_policy()
    ou_pol = Policy.ou_policy()
    ov = overall.summary()
    shadow = ov["ats_shadow_value"]
    ml_roi = ov["ml_shadow_value_roi"]
    ou_rec = ov["ou"]
    out = {
        "generated_for": "src/Utils/FrozenRecord.py — graded from locked pregame blocks only",
        "since": since,
        "definition_zh": "每場只評分開賽前最後一次輸出並凍結的預測（pregame.locked），結果一律以凍結當下的盤口結算；"
                         "沒有賽前快照的比賽不計；只有盤口、沒有模型輸出的比賽（開季頭幾天）也不計。",
        **ov,
        "pending_games": unfrozen,
        "games_without_pregame_snapshot": missing,
        "legacy_graded_games_without_block": legacy,
        "by_season": {s: b.summary() for s, b in sorted(buckets.items())},
        "reopen": {
            "ats": {
                "rule": "ats_shadow_value picks: n >= min_picks AND 95% CI lower bound > ci_lower_pct",
                "min_picks": ats_pol["reopen_min_frozen_picks"],
                "ci_lower_pct": ats_pol["reopen_ci_lower_pct"],
                "n": shadow["n"],
                "ci_lower": shadow["ci95"][0],
                "met": bool(shadow["n"] >= ats_pol["reopen_min_frozen_picks"]
                            and shadow["ci95"][0] is not None
                            and shadow["ci95"][0] > ats_pol["reopen_ci_lower_pct"]),
            },
            "ml_value": {
                "rule": "ml_shadow_value picks settled at the frozen moneyline: n >= min_picks AND ROI 95% CI lower bound > roi_ci_lower_pct",
                "min_picks": ml_pol["reopen_min_frozen_picks"],
                "roi_ci_lower_pct": ml_pol["reopen_roi_ci_lower_pct"],
                "n": ml_roi["n"],
                "roi_ci_lower": ml_roi["ci95"][0],
                "met": bool(ml_roi["n"] >= ml_pol["reopen_min_frozen_picks"]
                            and ml_roi["ci95"][0] is not None
                            and ml_roi["ci95"][0] > ml_pol["reopen_roi_ci_lower_pct"]),
            },
            "ou": {
                "rule": "frozen ou_pick vs actual total: n >= min_picks AND 95% CI lower bound > ci_lower_pct",
                "min_picks": ou_pol["reopen_min_frozen_picks"],
                "ci_lower_pct": ou_pol["reopen_ci_lower_pct"],
                "n": ou_rec["n"],
                "ci_lower": ou_rec["ci95"][0],
                "met": bool(ou_rec["n"] >= ou_pol["reopen_min_frozen_picks"]
                            and ou_rec["ci95"][0] is not None
                            and ou_rec["ci95"][0] > ou_pol["reopen_ci_lower_pct"]),
            },
        },
        "ats_shadow_rows": overall.ats_shadow_rows[-50:],
    }
    return out


def write_frozen_record(data_dir: Path, since: str | None = None) -> dict:
    since = since or Policy.ats_policy()["effective_from"]
    out = collect(data_dir, since=str(since)[:10])
    from datetime import datetime
    out["generated_at"] = datetime.now().isoformat(timespec="seconds")
    (data_dir / "frozen_record.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def fmt(r: dict) -> str:
    if not r.get("n"):
        return "0-0"
    return f"{r['wins']}-{r['losses']} ({r['hit_rate']}%, 95% CI {r['ci95'][0]}-{r['ci95'][1]}%)"
