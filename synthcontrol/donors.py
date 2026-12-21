"""Donor-pool hygiene: which coins are allowed into the twin.

Three kinds of series are kept out by default:

* pegged assets (stablecoins, fiat pairs, gold tokens, wrapped BTC/ETH): they
  have no independent market beta, or they are the same asset twice;
* leveraged wrappers (UP/DOWN/BULL/BEAR tokens): too much beta;
* anything quieter than ``min_daily_vol_pct``. A near-flat series is a weight
  sink: the solver loads it up to damp the twin, which pushes the whole market
  move into the measured gap.

Symbols may carry a quote suffix such as ``USDT``; the base is used for the
name checks.
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd

EXCLUDE_BASES = frozenset({
    "USDC", "FDUSD", "TUSD", "BUSD", "DAI", "USDP", "EURI", "AEUR", "USD1",
    "XUSD", "PAXG", "WBTC", "WBETH", "BETH", "USDE", "PYUSD", "EUR", "GBP",
    "RLUSD", "USDD", "USDS", "SUSDS", "BFUSD", "XAUT", "USTC", "JPY", "TRY",
})
EXCLUDE_SUFFIX = ("UPUSDT", "DOWNUSDT", "BULLUSDT", "BEARUSDT")
QUOTE = "USDT"
MIN_DAILY_VOL_PCT = 0.35
MIN_OBS = 20


def base_of(symbol: str, quote: str = QUOTE) -> str:
    return symbol[: -len(quote)] if quote and symbol.endswith(quote) else symbol


def is_eligible_donor(
    symbol: str,
    window: pd.DataFrame,
    exclude_bases: Iterable[str] = EXCLUDE_BASES,
    extra_exclude: Optional[Iterable[str]] = None,
    min_daily_vol_pct: float = MIN_DAILY_VOL_PCT,
) -> bool:
    """True if ``symbol`` may serve as a donor, given its prices in ``window``.

    ``extra_exclude`` takes further bases to drop, for example tokenized
    equities that trade on crypto venues but answer a different question.
    """
    base = base_of(symbol)
    blocked = set(exclude_bases) | set(extra_exclude or ())
    if base in blocked:
        return False
    if base.endswith(("UP", "DOWN")) or symbol.endswith(EXCLUDE_SUFFIX):
        return False
    series = window[symbol].dropna()
    if len(series) < MIN_OBS:
        return False
    daily = np.log(series).diff().dropna()
    return bool(daily.std() * 100.0 >= min_daily_vol_pct)
