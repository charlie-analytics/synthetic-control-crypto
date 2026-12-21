"""SYNTHETIC price panels with a planted event, for examples and tests.

Nothing here is market data. Returns come from a seeded factor model:

    r_{i,t} = beta_i * m_t + f_{s(i),t} + e_{i,t}

    m_t      market factor,  N(0, 3.0%)
    f_{k,t}  sector factor,  N(0, 1.5%), four sectors
    e_{i,t}  idiosyncratic,  N(0, sigma_i), sigma_i ~ U(0.5%, 1.5%)
    beta_i   ~ U(0.7, 1.4)

The target coin is a known convex mix of five donors from one sector plus a
little noise of its own, so the true twin exists and its weights are known.
From the event day the target's log returns are shifted by ``effect`` spread
evenly over ``effect_days`` days. The panel also carries the target's price
without the shift, which gives the true gap to check the estimate against.

Three distractor columns test the donor filters: a stablecoin (peg), a
leveraged UP token and a near-flat coin below the volatility floor.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class SyntheticPanel:
    """One seeded scenario. All values are SYNTHETIC."""
    prices: pd.DataFrame
    target: str
    event_date: pd.Timestamp
    effect: float
    true_weights: pd.Series
    target_counterfactual: pd.Series

    def true_gap(self, horizon: int) -> float:
        """Gap (percentage points) between actual and no-event target paths, ``horizon`` days in."""
        a = self.prices[self.target]
        c = self.target_counterfactual
        base = a.index[a.index < self.event_date][-1]
        day = a.index[a.index >= self.event_date][horizon - 1]
        return float((a[day] / a[base] - c[day] / c[base]) * 100.0)


def make_panel(
    n_donors: int = 60,
    days: int = 400,
    start: str = "2025-01-01",
    event_date: str = "2025-10-01",
    effect: float = -0.20,
    effect_days: int = 5,
    target: str = "TGTUSDT",
    seed: int = 11,
    distractors: bool = True,
) -> SyntheticPanel:
    """Build a seeded SYNTHETIC daily close panel with a planted event on ``target``."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=days, freq="D")
    n_sectors = 4

    m = rng.normal(0.0, 0.030, days)
    f = rng.normal(0.0, 0.015, (days, n_sectors))
    beta = rng.uniform(0.7, 1.4, n_donors)
    sector = rng.integers(0, n_sectors, n_donors)
    sigma = rng.uniform(0.005, 0.015, n_donors)
    e = rng.normal(0.0, 1.0, (days, n_donors)) * sigma
    R = m[:, None] * beta[None, :] + f[:, sector] + e
    names = [f"C{i + 1:02d}USDT" for i in range(n_donors)]

    # The true twin: five donors from the most populated sector, Dirichlet weights.
    home = np.bincount(sector, minlength=n_sectors).argmax()
    members = np.flatnonzero(sector == home)[:5]
    w_true = rng.dirichlet(np.ones(len(members)))
    r_cf = R[:, members] @ w_true + rng.normal(0.0, 0.008, days)

    ev = pd.Timestamp(event_date)
    shift = np.zeros(days)
    first = int(np.searchsorted(idx, ev))
    shift[first:first + effect_days] = effect / effect_days
    r_tgt = r_cf + shift

    def to_price(r, p0):
        r = r.copy()
        r[0] = 0.0
        return p0 * np.exp(np.cumsum(r))

    cols = {n: to_price(R[:, j], rng.uniform(0.5, 50.0)) for j, n in enumerate(names)}
    cols[target] = to_price(r_tgt, 10.0)
    if distractors:
        cols["USDCUSDT"] = to_price(rng.normal(0.0, 0.0005, days), 1.0)
        cols["C01UPUSDT"] = to_price(3.0 * R[:, 0], 5.0)
        cols["FLATUSDT"] = to_price(rng.normal(0.0, 0.002, days), 2.0)

    prices = pd.DataFrame(cols, index=idx)
    return SyntheticPanel(
        prices=prices,
        target=target,
        event_date=ev,
        effect=effect,
        true_weights=pd.Series(w_true, index=[names[j] for j in members]),
        target_counterfactual=pd.Series(to_price(r_cf, 10.0), index=idx, name=target),
    )
