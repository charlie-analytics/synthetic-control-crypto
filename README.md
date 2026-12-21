# synthetic-control-crypto

Measures what a single event did to one coin's price. It builds a synthetic twin for the coin, a long-only basket of other coins whose daily returns tracked it before the event, follows the twin after the event, and reads the gap between coin and twin as the event's effect. Significance comes from placebo runs: the same procedure applied to every coin the event did not touch.

## Why it matters for a quant researcher

Crypto prices move together. After a hack, a listing or a court ruling, the raw price change mixes the event with whatever the whole market did that week, and a before-and-after chart cannot separate the two. Synthetic control (Abadie, Diamond and Hainmueller, 2010) gives a data-driven counterfactual with transparent weights, and the placebo test gives a p-value that does not lean on a normality assumption. The approach suits event studies where there is one treated asset, a short pre-period and a large pool of untreated peers, which describes most single-coin events.

## Method

Inputs: a DataFrame of daily closes (one column per coin), a target column and an event date.

**1. Window and donor pool.** Take the days from `pre_days` before the event to `post_days` after it. Keep coins priced on every day of the window. Drop pegged assets, leveraged wrappers and any coin whose daily log-return standard deviation is below 0.35%: a near-flat series acts as a weight sink, damping the twin and pushing the market move into the gap. Keep the `donor_cap` donors with the highest pre-event return correlation to the target.

**2. Weights.** On pre-event daily log returns (the fit stops the day before the event, so the event day's own reaction counts toward the effect):

```
min_w  || R w - r ||^2     subject to  w_j >= 0,  sum_j w_j = 1
```

R is the T x J matrix of donor returns and r the target's. The problem is solved with FISTA, an accelerated projected gradient method. Each step is

```
w_{k+1} = Proj_simplex( y_k - (1/L) * (R'R y_k - R'r) ),     L = largest eigenvalue of R'R
```

followed by the Nesterov momentum update. The projection onto the simplex is the sort-based one: sort v descending into u, find the largest rho with u_rho - (sum_{i<=rho} u_i - 1) / rho > 0, set theta = (sum_{i<=rho} u_i - 1) / rho and return max(v - theta, 0). numpy only.

**3. Gap.** From the event day, compound both legs:

```
path_target(d) = (exp(sum_{t=1..d} r_t) - 1) * 100
path_twin(d)   = (exp(sum_{t=1..d} R_t w) - 1) * 100
gap(d)         = path_target(d) - path_twin(d)          # percentage points
```

The reported effect is `gap(horizon)`.

**4. Placebos and p-values.** Each donor in turn is treated as if it were the target, with its own best-correlated comparators and its own fitted weights, giving n placebo gap paths. For every day d:

```
p(d) = (1 + #{placebos with |gap_placebo(d)| >= |gap(d)|}) / (1 + n)
```

The smallest attainable p is 1 / (n + 1).

**5. How long the effect stayed visible.** The longest unbroken run of days with p(d) <= 0.10 is a maximum over many correlated daily tests, so on its own it would fire too often. It is calibrated against the same statistic computed for each placebo (each placebo's daily p-values come from the other placebos), giving a run-length p-value.

**6. Diagnostics.** Pre-event tracking error (standard deviation of the daily twin-minus-target return), pre-event fit correlation, the peak gap within the horizon and the first day it is back halfway. `summarize` turns these into a confidence label (strong at p <= 0.05, moderate at p <= 0.15, weak otherwise) and plain-language notes.

## How to run

Python 3.9 or later.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest
python examples/run_example.py
python -m pytest -q
```

Using your own data:

```python
from synthcontrol import run_event, summarize

# prices: DataFrame of daily closes, DatetimeIndex, one column per coin
res = run_event(prices, target="XYZUSDT", event_date="2025-06-01",
                pre_days=90, post_days=60, horizon=30)
print(res["event_move"], res["p_value"])
print(res["weights"].head())
print(summarize(res)["headline"])
```

Column names may carry a quote suffix such as `USDT`; the donor filters strip it before checking the exclusion lists. Pass `exclude_donors=[...]` to keep coins you know were also affected out of the pool.

## Example output

From `python examples/run_example.py`. The panel is synthetic: a seeded factor model (market factor, four sector factors and idiosyncratic noise) with 60 donor coins, a target built as a known mix of five donors, a planted -20% log move spread over the first five days after the event, and three distractor columns (a stablecoin, a leveraged token and a near-flat coin) to exercise the filters. Because the truth is known, the output prints the true gap next to the estimate.

```
SYNTHETIC DATA from a seeded factor model. These are not market prices.

=== Planted effect: -20% log move over 5 days ===
donors used 60, placebos 60, horizon 30 days
pre-event fit: tracking error 0.71% a day, correlation 0.978
target move     -18.95%
twin move        -2.66%
estimated gap   -16.29 pts   (true gap -17.95 pts)
placebo p      0.033   (1 of 60 placebos as extreme)
longest run of days with p <= 0.10: 60 (run-length p 0.016)
confidence: strong
TGTUSDT moved -18.9% over 30 days against -2.7% for its twin: an estimated event effect of -16.3 points (placebo p = 0.033).
  - The gap stood clear of placebo drift from day 1 to day 60 (60 days); placebos produce a run that long 2% of the time.

Fitted weights against the true twin (weights >= 0.5%):
         fitted   true
C05USDT   0.302  0.492
C11USDT   0.183  0.187
C03USDT   0.167  0.039
C10USDT   0.152  0.225
C50USDT   0.096  0.000
C38USDT   0.053  0.000
C02USDT   0.035  0.057
C53USDT   0.013  0.000
sum of fitted weights 1.000000, min weight 0.000000
kept out of the donor pool: USDCUSDT, C01UPUSDT, FLATUSDT

=== No event (same panel, effect removed) ===
donors used 60, placebos 60, horizon 30 days
pre-event fit: tracking error 0.71% a day, correlation 0.978
target move      -1.00%
twin move        -2.66%
estimated gap    +1.66 pts   (true gap +0.00 pts)
placebo p      0.721   (43 of 60 placebos as extreme)
longest run of days with p <= 0.10: 0 (run-length p 1.000)
confidence: weak
TGTUSDT moved -1.0% over 30 days and its twin moved -2.7%; the +1.7 point gap is too small to attribute to the event.
  - The gap never separated from placebo drift on any single day.
  - The gap peaked at -2.9 points on day 18 and was back halfway by day 20.

=== Detection across seeds (horizon 30 days, reject at p <= 0.05) ===
 seed  planted  true_gap  estimate  p_value
    1     -0.2   -18.248   -22.237    0.016
    1      0.0     0.000    -3.989    0.410
    2     -0.2   -15.853   -22.466    0.016
    2      0.0     0.000    -6.614    0.213
    3     -0.2   -19.217   -23.316    0.016
    3      0.0     0.000    -4.099    0.557
    4     -0.2   -21.385   -29.594    0.016
    4      0.0     0.000    -8.209    0.295
    5     -0.2   -16.351   -24.078    0.016
    5      0.0     0.000    -7.726    0.262
    6     -0.2   -17.425   -16.554    0.033
    6      0.0     0.000     0.871    0.902
    7     -0.2   -22.146   -17.342    0.016
    7      0.0     0.000     4.803    0.541
    8     -0.2   -20.883   -25.166    0.033
    8      0.0     0.000    -4.282    0.607
planted -0.20: rejected in 100% of seeds, mean |estimate - truth| 5.07 pts
planted +0.00: rejected in 0% of seeds, mean |estimate - truth| 5.07 pts
```

What the run shows: across these eight seeds the planted effect is found with p at or near the floor in every seed, the no-event panels are never rejected, and the mean absolute error of the estimate against the true gap is about 5 points. Weight recovery is partial because donors in one sector share factors, so several baskets track the target almost equally well. A +10% planted move on the same generator was not rejected at the 5% level in any of the four seeds tried (p-values from 0.07 to 0.64). The test has limited power for effects close to the size of normal 30-day idiosyncratic drift.

## Limits and caveats

- The example data is synthetic. The detection rates above describe this generator and will be lower on real coins, where idiosyncratic moves are larger and fatter-tailed.
- The method assumes no other shock hit the target alone in the window, and that donors were not affected by the event. Market-wide events (an exchange failure, a regulatory action on the whole sector) break the second assumption, and a twin built from affected coins understates the effect.
- With n placebos the p-value cannot go below 1 / (n + 1). Small pools give coarse p-values.
- The fit uses only pre-event returns. A target that had no close relatives in that window gets a loose twin; check the tracking error and fit correlation before reading the gap.
- Event dates matter. Use the first day the market could react, and widen or shift the window if information leaked earlier.
- This is research code. It is not investment advice and comes with no warranty.

## License

MIT. See [LICENSE](LICENSE).
