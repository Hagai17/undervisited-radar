#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from the input
directory and writes {"ranked": [...]} to the output directory: the eligible
games (total visits < 25,000) most likely to reach 100,000 visits within the
30 days after the snapshot, likeliest first, at most 10.

Method: a logistic forecaster over 25 features of each game's 14-day visit
history (log-linear growth rate, the growth rate it would need to reach
100k in 30 days, how smoothly it grew, recent level, favorites share,
session length, age, plus week-level platform momentum), fitted offline on
the 12 public practice snapshots. A week gate suppresses picks entirely
when the platform as a whole is not growing; the number of picks is chosen
by maximising expected DCG. Standard library only, deterministic.
"""

import json
import math
import os
import statistics
import sys

ELIGIBLE_BELOW = 25000
BREAKOUT_TARGET = 100000
FORECAST_DAYS = 30
MAX_PICKS = 10
MIN_PROB = 0.15
MOMENTUM_GATE = 1.05
EXPECTED_BREAKOUT_SCALE = 1.5

# Fitted logistic coefficients (full fit on the 12 practice snapshots,
# L2 = 1.0, features standardised with the means/scales below).
COEF = [
    0.446316, -0.406689, 0.552432, 0.390437, 0.03957, 0.213546,
    0.458265, 0.312318, -0.977926, 0.260179, 0.381825, -0.201574,
    -0.377934, 0.429623, -0.151875, -0.022775, 0.257894, -0.76968,
    0.286107, -0.009988, 0.711653, -0.738978, 0.134565, 0.358223,
    0.278157,
]
MEAN = [
    0.015252, 0.175704, -0.160452, 4.712229, 0.384775, 0.799426,
    0.052467, 13.89871, 3.572775, 8.060291, -3.333877, 1.236141,
    0.256344, 0.652322, 0.009362, 0.015594, 0.006232, 4.849072,
    1.433299, 1.352264, 0.16172, 0.001336, 0.020269, 0.705901,
    0.003818,
]
SCALE = [
    0.086941, 0.079035, 0.128424, 1.546112, 0.335252, 2.234739,
    0.029847, 7.748136, 1.581743, 1.31499, 1.578948, 0.212167,
    0.436614, 1.810813, 0.159708, 0.152121, 0.080619, 4.136876,
    0.460345, 0.341341, 0.092662, 0.012234, 0.023048, 0.159295,
    0.009612,
]
INTERCEPT = -5.971983


def log_trend(series):
    """Slope, scatter and fit quality of log(daily visits) over time.

    Only days with visits > 0 take part. Fewer than three such days means
    no trend can be read: slope 0, large scatter, zero fit quality.
    """
    hits = [i for i, v in enumerate(series) if v > 0]
    if len(hits) < 3:
        return 0.0, 9.9, 0.0
    xs = [float(i) for i in hits]
    ys = [math.log(series[i]) for i in hits]
    xm = sum(xs) / len(xs)
    ym = sum(ys) / len(ys)
    denom = sum((x - xm) ** 2 for x in xs)
    slope = sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / denom if denom else 0.0
    resid_sq = sum((y - (ym + slope * (x - xm))) ** 2 for x, y in zip(xs, ys))
    total_sq = sum((y - ym) ** 2 for y in ys)
    scatter = math.sqrt(resid_sq / max(len(hits) - 2, 1))
    fit = 1.0 - resid_sq / total_sq if total_sq > 0 else 0.0
    return slope, scatter, fit


def required_growth(visits_now, daily_base):
    """Daily growth rate a game needs to reach BREAKOUT_TARGET in 30 days.

    Assumes visits keep compounding from `daily_base` per day. Returns 0
    when the current pace already suffices, 9.9 when there is no base to
    grow from.
    """
    shortfall = BREAKOUT_TARGET - visits_now
    if daily_base <= 0:
        return 9.9
    if daily_base * FORECAST_DAYS >= shortfall:
        return 0.0
    lo, hi = 0.0, 2.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        projected = daily_base * sum((1.0 + mid) ** t for t in range(1, FORECAST_DAYS + 1))
        if projected < shortfall:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def _ols_slope(xs, ys):
    """Ordinary least-squares slope of ys on xs; 0 when it is undefined."""
    if len(xs) < 2:
        return 0.0
    xm = sum(xs) / len(xs)
    ym = sum(ys) / len(ys)
    denom = sum((x - xm) ** 2 for x in xs)
    if not denom:
        return 0.0
    return sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / denom


def shape_features(game):
    """Per-game features that describe how its visits moved, not just how
    many there were: early vs late log-slopes, acceleration, and whether
    the last few days kept pace with the days before them."""
    daily = game["daily_visits"]
    early_idx = [i for i, v in enumerate(daily) if v > 0 and i < 7]
    late_idx = [i for i, v in enumerate(daily) if v > 0 and i >= 7]
    slope_early = _ols_slope(early_idx, [math.log(daily[i]) for i in early_idx])
    slope_late = _ols_slope(late_idx, [math.log(daily[i]) for i in late_idx])
    step_now = (daily[-1] - daily[-4]) / 3.0 if len(daily) >= 4 else 0.0
    step_before = (daily[-4] - daily[-7]) / 3.0 if len(daily) >= 7 else 0.0
    if step_before > -0.9:
        step_ratio = min(9.0, max(0.05, (step_now + 1.0) / (step_before + 1.0)))
    else:
        step_ratio = 9.0
    return slope_late - slope_early, slope_late, slope_early, step_ratio


def platform_week(snapshot):
    """Week-level context shared by every game in the snapshot.

    Returns (drift, momentum, momentum_3d, share_of_fast_growers):
    drift compares the second week of daily visits with the first across
    all games; momentum compares the platform's last day with its first;
    share_of_fast_growers is the fraction of eligible games whose log
    trend exceeds 0.1 per day.
    """
    games = snapshot["games"]
    first_week = sum(sum(g["daily_visits"][:7]) for g in games)
    second_week = sum(sum(g["daily_visits"][-7:]) for g in games)
    drift = second_week / max(first_week, 1)

    width = min(len(g["daily_visits"]) for g in games)
    day_totals = [sum(g["daily_visits"][t] for g in games) for t in range(width)]
    momentum = day_totals[-1] / max(day_totals[0], 1)
    momentum_3d = sum(day_totals[-3:]) / max(sum(day_totals[:3]), 1)

    fast = 0
    eligible = 0
    for g in games:
        if g["visits"] >= ELIGIBLE_BELOW:
            continue
        eligible += 1
        slope, _, _ = log_trend(g["daily_visits"])
        if slope > 0.1:
            fast += 1
    share_fast = fast / eligible if eligible else 0.0
    return drift, momentum, momentum_3d, share_fast


def game_vector(game, drift, momentum, momentum_3d, share_fast):
    """The 25 standardised-model inputs for one game, in COEF order."""
    daily = game["daily_visits"]
    recent3 = sum(daily[-3:]) / 3.0
    slope, scatter, fit = log_trend(daily)
    need = required_growth(game["visits"], recent3)
    shortfall = BREAKOUT_TARGET - game["visits"]
    middle = statistics.median(daily[-7:-1]) if len(daily) >= 2 else 1.0
    last_day_jump = math.log(daily[-1] / max(middle, 1.0))
    accel, slope_late, slope_early, step_ratio = shape_features(game)
    raw = [
        slope,
        need,
        slope - need,
        math.log1p(recent3),
        fit,
        scatter,
        game["favorites"] / max(game["visits"], 1),
        game["avg_session_min"],
        math.log(game["days_since_release"]),
        math.log1p(game["visits"]),
        math.log((recent3 + 1.0) / (shortfall / 30.0 + 1.0)),
        drift,
        1.0 if game["days_since_release"] < 14 else 0.0,
        last_day_jump,
        accel,
        slope_late,
        slope_early,
        step_ratio,
        momentum,
        momentum_3d,
        share_fast,
        slope * need,
        fit * (game["favorites"] / max(game["visits"], 1)),
        math.log1p(recent3) * need,
        slope_early * slope,
    ]
    return raw


def breakout_probability(raw):
    """Logistic score of one raw feature vector."""
    total = INTERCEPT
    for value, coef, mean, scale in zip(raw, COEF, MEAN, SCALE):
        total += coef * (value - mean) / scale
    total = max(-30.0, min(30.0, total))
    return 1.0 / (1.0 + math.exp(-total))


def best_pick_count(sorted_probs, expected_breakouts):
    """How many of the top picks to keep, maximising expected DCG.

    A pick at rank i is worth 1/log2(i+1) if it breaks out; the score is
    divided by the ideal DCG over max(k, expected breakouts) ranks, so
    listing extra long shots costs points once the list outruns the
    breakouts it can plausibly hold.
    """
    rank_weight = [1.0 / math.log2(i + 2) for i in range(MAX_PICKS)]
    best_k, best_value = 0, 0.0
    # A snapshot may hold fewer eligible games than MAX_PICKS (the brief's
    # example has just one); never look past the list we were given.
    for k in range(0, min(MAX_PICKS, len(sorted_probs)) + 1):
        gain = sum(sorted_probs[i] * rank_weight[i] for i in range(k))
        denom_n = max(k, min(MAX_PICKS, int(round(expected_breakouts))))
        ideal = sum(rank_weight[:denom_n])
        value = gain / ideal if ideal > 0 else 0.0
        if value > best_value:
            best_value, best_k = value, k
    return best_k


def rank_snapshot(snapshot):
    """Return the ranked list of game ids for one snapshot."""
    drift, momentum, momentum_3d, share_fast = platform_week(snapshot)
    if momentum < MOMENTUM_GATE:
        # A platform that is not growing produced no breakouts in the
        # practice weeks; an empty list is the only way to score there.
        return []
    scored = []
    for game in snapshot["games"]:
        if game["visits"] >= ELIGIBLE_BELOW:
            continue
        raw = game_vector(game, drift, momentum, momentum_3d, share_fast)
        scored.append((breakout_probability(raw), game["id"]))
    scored.sort(key=lambda item: -item[0])
    expected = sum(prob for prob, _ in scored) * EXPECTED_BREAKOUT_SCALE
    keep = best_pick_count([prob for prob, _ in scored[:MAX_PICKS]], expected)
    return [gid for prob, gid in scored[:keep] if prob >= MIN_PROB]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    inputs = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not inputs:
        raise SystemExit("no .in file in input dir")
    name = inputs[0]
    with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank_snapshot(snapshot)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, name[:-3] + ".out")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
