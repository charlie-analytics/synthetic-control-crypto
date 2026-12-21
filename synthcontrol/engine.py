"""Synthetic-control event study for one coin around one date.

Given a panel of daily closes (columns = coins, index = dates), the engine

1. takes a window from ``pre_days`` before the event to ``post_days`` after it,
   keeping only coins priced on every day of the window;
2. filters the donor pool (see ``donors.py``) and keeps the ``donor_cap`` donors
   most correlated with the target over the pre-event window;
3. fits non-negative, sum-to-one weights on pre-event daily log returns, so the
   twin is a long-only basket of real coins;
4. compounds target and twin from the event day and measures the gap
   (target minus twin, in percentage points of cumulative return);
5. runs the identical procedure on every donor as a placebo, each with its own
   best comparators, and reads significance off the placebo distribution.

The event day's own return belongs to the answer, so the fit stops the day
before the event and the measurement starts on the event day.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Iterable, Optional, Tuple

import numpy as np
import pandas as pd

from .donors import is_eligible_donor
from .solver import fit_weights

MIN_WINDOW_DAYS = 30
MIN_PRE, MIN_POST = 25, 5
MIN_DONORS = 12
MIN_PLACEBO_DONORS = 10


def log_returns(frame: pd.DataFrame) -> pd.DataFrame:
    return np.log(frame).diff().replace([np.inf, -np.inf], np.nan)


def cumulative_path(returns, weights: Optional[np.ndarray] = None):
    """Cumulative percent move from the first day: (exp(sum r) - 1) * 100."""
    cum = returns.cumsum() if weights is None else (returns @ weights).cumsum()
    return (np.exp(cum) - 1.0) * 100.0


def placebo_p_values(gap: np.ndarray, placebo_matrix: np.ndarray) -> np.ndarray:
    """Day-by-day permutation p-value of the target gap against placebo gaps.

        p_d = (1 + #{placebos with |gap_placebo_d| >= |gap_d|}) / (1 + n_placebos)

    The +1 counts the target itself, so p never reaches zero and the smallest
    attainable value is 1 / (n_placebos + 1).
    """
    n = placebo_matrix.shape[0]
    if n == 0:
        return np.full(gap.shape[0], np.nan)
    more = (np.abs(placebo_matrix) >= np.abs(gap)[None, :]).sum(axis=0)
    return (more + 1) / (n + 1)


def longest_run(p_by_day: Iterable[float], alpha: float = 0.10) -> Tuple[int, Optional[int], Optional[int]]:
    """Longest unbroken stretch of days with p <= alpha, as (length, first_day, last_day), 1-based."""
    best, best_from, best_to = 0, None, None
    run_len, run_start = 0, None
    for i, day_p in enumerate(p_by_day):
        if day_p == day_p and day_p <= alpha:
            run_start = i + 1 if run_len == 0 else run_start
            run_len += 1
            if run_len > best:
                best, best_from, best_to = run_len, run_start, i + 1
        else:
            run_len, run_start = 0, None
    return best, best_from, best_to


def _to_index_tz(ts, index: pd.DatetimeIndex) -> pd.Timestamp:
    ts = pd.Timestamp(ts)
    if index.tz is not None and ts.tzinfo is None:
        ts = ts.tz_localize(index.tz)
    elif index.tz is None and ts.tzinfo is not None:
        ts = ts.tz_convert(None)
    return ts.normalize()


def run_event(
    prices: pd.DataFrame,
    target: str,
    event_date,
    pre_days: int = 90,
    post_days: int = 60,
    donor_cap: int = 90,
    horizon: int = 30,
    placebos: bool = True,
    exclude_donors: Optional[Iterable[str]] = None,
    alpha: float = 0.10,
) -> dict:
    """Fit a twin for ``target`` around ``event_date`` and measure the gap it leaves.

    Returns a dict. ``ok`` is False with a ``reason`` when the data cannot
    support an honest twin. Key outputs when ``ok`` is True:

    raw_move       target cumulative % move at ``horizon``
    market_move    twin cumulative % move at ``horizon``
    event_move     raw_move - market_move (the estimated event effect)
    p_value        placebo p-value of |event_move| at ``horizon``
    weights        donor weights (pd.Series, sum to 1)
    tracking_error pre-event sd of daily twin-minus-target return, in %
    visible_days   longest run of days with daily p <= alpha
    visible_p      that run length calibrated against placebo run lengths
    """
    if target not in prices.columns:
        return {"ok": False, "reason": f"No price history for {target}."}
    prices = prices.sort_index()
    event_ts = _to_index_tz(event_date, prices.index)
    if event_ts <= prices.index.min() or event_ts > prices.index.max():
        return {"ok": False, "reason": "Event date is outside the price history."}

    pre_start = event_ts - timedelta(days=pre_days)
    post_end = event_ts + timedelta(days=post_days)
    window = prices.loc[(prices.index >= pre_start) & (prices.index <= post_end)]
    if len(window) < MIN_WINDOW_DAYS:
        return {"ok": False, "reason": "Not enough daily prices around that date."}

    # A donor must be priced on every day of the window, or it cannot be matched or followed.
    complete = window.columns[window.notna().all()].tolist()
    if target not in complete:
        return {"ok": False, "reason": f"{target} was not trading for the full window."}
    excluded = set(exclude_donors or [])
    eligible = [c for c in complete if c != target and c not in excluded and is_eligible_donor(c, window)]
    if len(eligible) < MIN_DONORS:
        return {"ok": False, "reason": "Too few coins trading across this window to build a twin."}

    rets = log_returns(window[[target] + eligible]).dropna()
    pre = rets[rets.index < event_ts]
    post = rets[rets.index >= event_ts]
    if len(pre) < MIN_PRE or len(post) < MIN_POST:
        return {"ok": False, "reason": "The window is too short on one side of the event."}

    # Keep the donors that tracked the target most closely before the event.
    corr_all = pre[eligible].corr()
    corr = pre[eligible].corrwith(pre[target]).dropna().sort_values(ascending=False)
    donors = corr.head(donor_cap).index.tolist()
    if len(donors) < MIN_DONORS:
        return {"ok": False, "reason": "Too few comparable coins to build an honest twin."}

    R, r = pre[donors].to_numpy(), pre[target].to_numpy()
    w = fit_weights(R, r)
    resid = R @ w - r
    tracking_error = float(np.std(resid) * 100.0)
    pre_fit_corr = float(np.corrcoef(R @ w, r)[0, 1]) if len(r) > 2 else float("nan")

    pre_actual, pre_twin = cumulative_path(pre[target]), cumulative_path(pre[donors], w)
    full_actual, full_twin = cumulative_path(rets[target]), cumulative_path(rets[donors], w)
    post_actual = cumulative_path(post[target])
    post_twin = cumulative_path(post[donors], w)
    gap = post_actual - post_twin

    available = len(gap)
    horizon = int(max(1, min(horizon, available)))

    # Placebos: the same procedure on coins the event did not touch. Each placebo
    # gets its own best-correlated comparators. Reusing the target's donors would
    # handicap the placebos, widen the null and make the real gap look ordinary.
    # No placebo is dropped for fitting badly.
    rows, names = [], []
    if placebos:
        for cand in donors:
            pool = [c for c in corr_all.columns if c != cand]
            ranked = corr_all.loc[pool, cand].dropna().sort_values(ascending=False)
            others = ranked.head(donor_cap).index.tolist()
            if len(others) < MIN_PLACEBO_DONORS:
                continue
            wc = fit_weights(pre[others].to_numpy(), pre[cand].to_numpy())
            g = cumulative_path(post[cand]) - cumulative_path(post[others], wc)
            rows.append(g.to_numpy()[:available])
            names.append(cand)
    placebo_matrix = np.vstack(rows) if rows else np.empty((0, available))
    n_pl = placebo_matrix.shape[0]

    gap_arr = gap.to_numpy()[:available]
    p_by_day = placebo_p_values(gap_arr, placebo_matrix)
    more_extreme = (np.abs(placebo_matrix) >= np.abs(gap_arr)[None, :]).sum(axis=0) if n_pl else np.zeros(available, int)

    # Longest stretch where the gap stands out. Taking the longest run maximises over
    # many correlated daily tests, so it is calibrated against the same statistic
    # computed for each placebo (leave-one-out against the other placebos).
    visible_days, visible_from, visible_to = longest_run(p_by_day, alpha)
    placebo_runs = np.array([])
    if n_pl > 2:
        runs = []
        for i in range(n_pl):
            rest = np.delete(placebo_matrix, i, axis=0)
            runs.append(longest_run(placebo_p_values(placebo_matrix[i], rest), alpha)[0])
        placebo_runs = np.array(runs)
    run_p = float((np.sum(placebo_runs >= visible_days) + 1) / (placebo_runs.size + 1)) if placebo_runs.size else float("nan")

    inside = gap_arr[:horizon]
    peak_idx = int(np.argmax(np.abs(inside)))
    worst_gap, worst_day = float(inside[peak_idx]), peak_idx + 1

    # Half-life of the effect: first day after the peak when the gap is back at least halfway.
    healed = None
    if worst_day < horizon:
        half = worst_gap / 2.0
        tail = inside[worst_day - 1:]
        hits = np.nonzero(tail >= half)[0] if worst_gap < 0 else np.nonzero(tail <= half)[0]
        if hits.size and hits[0] > 0:
            healed = int(worst_day + hits[0])

    return {
        "ok": True,
        "target": target,
        "event_date": event_ts,
        "pre_days": pre_days,
        "post_days": available,
        "horizon": horizon,
        "raw_move": float(post_actual.iloc[horizon - 1]),
        "market_move": float(post_twin.iloc[horizon - 1]),
        "event_move": float(gap_arr[horizon - 1]),
        "worst_gap": worst_gap,
        "worst_day": worst_day,
        "healed_day": healed,
        "tracking_error": tracking_error,
        "pre_fit_corr": pre_fit_corr,
        "weights": pd.Series(w, index=donors).sort_values(ascending=False),
        "donor_count": len(donors),
        "pre_actual": pre_actual,
        "pre_twin": pre_twin,
        "full_actual": full_actual,
        "full_twin": full_twin,
        "post_actual": post_actual,
        "post_twin": post_twin,
        "gap": gap,
        "p_by_day": p_by_day,
        "visible_days": visible_days,
        "visible_from": visible_from,
        "visible_to": visible_to,
        "visible_p": run_p,
        "placebo_names": names,
        "placebo_matrix": placebo_matrix,
        "placebo_runs": placebo_runs,
        "placebo_count": n_pl,
        "placebo_more_extreme": int(more_extreme[horizon - 1]) if n_pl else 0,
        "p_value": float(p_by_day[horizon - 1]),
    }
