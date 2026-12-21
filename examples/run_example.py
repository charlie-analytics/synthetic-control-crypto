"""Synthetic-control event study on a SYNTHETIC panel with a planted event.

    python examples/run_example.py

The panel comes from synthcontrol.synthetic: a seeded factor model with a known
twin and a known event effect, so the estimate can be checked against the truth.
To run on real data, pass your own DataFrame of daily closes to run_event.
"""

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from synthcontrol import run_event, summarize  # noqa: E402
from synthcontrol.synthetic import make_panel  # noqa: E402


def show(label, panel, res):
    print(f"\n=== {label} ===")
    print(f"donors used {res['donor_count']}, placebos {res['placebo_count']}, horizon {res['horizon']} days")
    print(f"pre-event fit: tracking error {res['tracking_error']:.2f}% a day, correlation {res['pre_fit_corr']:.3f}")
    print(f"target move    {res['raw_move']:+7.2f}%")
    print(f"twin move      {res['market_move']:+7.2f}%")
    print(f"estimated gap  {res['event_move']:+7.2f} pts   (true gap {panel.true_gap(res['horizon']):+.2f} pts)")
    print(f"placebo p      {res['p_value']:.3f}   ({res['placebo_more_extreme']} of {res['placebo_count']} placebos as extreme)")
    print(f"longest run of days with p <= 0.10: {res['visible_days']} (run-length p {res['visible_p']:.3f})")
    s = summarize(res)
    print(f"confidence: {s['confidence']}")
    print(s["headline"])
    for n in s["notes"]:
        print(f"  - {n}")


def main():
    print("SYNTHETIC DATA from a seeded factor model. These are not market prices.")

    panel = make_panel(effect=-0.20, seed=11)
    res = run_event(panel.prices, panel.target, panel.event_date, pre_days=90, post_days=60, horizon=30)
    show("Planted effect: -20% log move over 5 days", panel, res)

    print("\nFitted weights against the true twin (weights >= 0.5%):")
    w = pd.DataFrame({"fitted": res["weights"], "true": panel.true_weights}).fillna(0.0)
    w = w[(w["fitted"] >= 0.005) | (w["true"] > 0)].sort_values("fitted", ascending=False)
    print(w.round(3).to_string())
    print(f"sum of fitted weights {res['weights'].sum():.6f}, min weight {res['weights'].min():.6f}")
    excluded = [c for c in ["USDCUSDT", "C01UPUSDT", "FLATUSDT"] if c not in res["weights"].index]
    print(f"kept out of the donor pool: {', '.join(excluded)}")

    null = make_panel(effect=0.0, seed=11)
    show("No event (same panel, effect removed)", null, run_event(null.prices, null.target, null.event_date))

    print("\n=== Detection across seeds (horizon 30 days, reject at p <= 0.05) ===")
    rows = []
    for seed in range(1, 9):
        for eff in (-0.20, 0.0):
            p = make_panel(effect=eff, seed=seed)
            r = run_event(p.prices, p.target, p.event_date)
            rows.append({"seed": seed, "planted": eff, "true_gap": p.true_gap(r["horizon"]),
                         "estimate": r["event_move"], "p_value": r["p_value"]})
    df = pd.DataFrame(rows)
    print(df.round(3).to_string(index=False))
    for eff, g in df.groupby("planted"):
        rate = (g["p_value"] <= 0.05).mean()
        err = (g["estimate"] - g["true_gap"]).abs().mean()
        print(f"planted {eff:+.2f}: rejected in {rate:.0%} of seeds, mean |estimate - truth| {err:.2f} pts")


if __name__ == "__main__":
    main()
