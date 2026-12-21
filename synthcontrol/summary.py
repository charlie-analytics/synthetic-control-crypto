"""Plain-language reading of one run, with the caveats attached."""

from __future__ import annotations

from typing import Optional


def confidence_label(p: float) -> str:
    """strong (p <= 0.05), moderate (<= 0.15), weak, or untested (no placebos)."""
    if p != p:
        return "untested"
    if p <= 0.05:
        return "strong"
    if p <= 0.15:
        return "moderate"
    return "weak"


def summarize(result: dict, name: Optional[str] = None, min_effect: float = 2.5) -> dict:
    """Turn a ``run_event`` result into a headline, a confidence label and notes.

    ``min_effect`` is the gap (percentage points) below which the effect is
    reported as negligible whatever its p-value.
    """
    if not result.get("ok"):
        return {"headline": "", "confidence": "none", "notes": [result.get("reason", "")]}

    name = name or result["target"]
    raw, mkt, ev = result["raw_move"], result["market_move"], result["event_move"]
    days, p = result["horizon"], result["p_value"]
    seen, run_p = result["visible_days"], result.get("visible_p", float("nan"))
    seen_credible = seen >= 3 and run_p == run_p and run_p <= 0.10
    confidence = confidence_label(p)
    notes = []

    if abs(ev) < min_effect:
        headline = (f"{name} moved {raw:+.1f}% over {days} days and its twin moved {mkt:+.1f}%; "
                    f"the {ev:+.1f} point gap is too small to attribute to the event.")
    elif confidence == "weak" and not seen_credible:
        headline = (f"{name} ended {ev:+.1f} points against its twin, but {result['placebo_more_extreme']} of "
                    f"{result['placebo_count']} placebo coins drifted at least as far.")
    else:
        headline = (f"{name} moved {raw:+.1f}% over {days} days against {mkt:+.1f}% for its twin: "
                    f"an estimated event effect of {ev:+.1f} points (placebo p = {p:.3f}).")

    if seen_credible:
        notes.append(f"The gap stood clear of placebo drift from day {result['visible_from']} to day "
                     f"{result['visible_to']} ({seen} days); placebos produce a run that long "
                     f"{run_p * 100:.0f}% of the time.")
    elif seen >= 3:
        notes.append(f"The gap stood clear for {seen} days, but placebos produce a run that long "
                     f"{run_p * 100:.0f}% of the time, so the run is not evidence on its own.")
    elif seen == 0 and confidence != "strong":
        notes.append("The gap never separated from placebo drift on any single day.")
    if result["tracking_error"] > 4.0:
        notes.append(f"Pre-event tracking error of {result['tracking_error']:.1f}% a day is loose; "
                     "treat the size as approximate.")
    if result["pre_fit_corr"] < 0.80:
        notes.append(f"Pre-event fit correlation is {result['pre_fit_corr']:.2f}, a weak match.")
    if result.get("healed_day"):
        notes.append(f"The gap peaked at {result['worst_gap']:+.1f} points on day {result['worst_day']} "
                     f"and was back halfway by day {result['healed_day']}.")

    return {
        "headline": headline,
        "confidence": confidence,
        "event_share_pct": abs(ev) / abs(raw) * 100 if abs(raw) > 0.5 else float("nan"),
        "notes": notes,
    }
