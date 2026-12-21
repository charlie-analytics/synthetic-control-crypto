import numpy as np
import pandas as pd
import pytest

from synthcontrol import (cumulative_path, fit_weights, is_eligible_donor, longest_run,
                          placebo_p_values, project_simplex, run_event, summarize)
from synthcontrol.synthetic import make_panel


@pytest.fixture(scope="module")
def planted():
    panel = make_panel(effect=-0.20, seed=11)
    return panel, run_event(panel.prices, panel.target, panel.event_date)


@pytest.fixture(scope="module")
def null():
    panel = make_panel(effect=0.0, seed=11)
    return panel, run_event(panel.prices, panel.target, panel.event_date)


# ---------- solver ----------

def test_projection_lands_on_simplex():
    rng = np.random.default_rng(0)
    for _ in range(50):
        v = rng.normal(0, 3, 12)
        w = project_simplex(v)
        assert w.min() >= 0
        assert w.sum() == pytest.approx(1.0)
    # A point already on the simplex is its own projection.
    p = np.array([0.2, 0.5, 0.3])
    np.testing.assert_allclose(project_simplex(p), p)
    # Hand-worked: (1, 0) projects to itself; (2, 0) shifts by theta = 1 to (1, 0); (1, 1) to (0.5, 0.5).
    np.testing.assert_allclose(project_simplex(np.array([2.0, 0.0])), [1.0, 0.0])
    np.testing.assert_allclose(project_simplex(np.array([1.0, 1.0])), [0.5, 0.5])


def test_fit_recovers_known_convex_weights():
    rng = np.random.default_rng(1)
    R = rng.normal(0, 0.03, (200, 8))
    w_true = np.array([0.5, 0.3, 0.2, 0, 0, 0, 0, 0])
    w = fit_weights(R, R @ w_true, iters=5000)
    assert w.min() >= 0
    assert w.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(w, w_true, atol=1e-3)


def test_fit_stays_long_only_when_unconstrained_answer_is_not():
    # Target = 2 * donor0 - donor1: least squares would want weights (2, -1).
    rng = np.random.default_rng(2)
    R = rng.normal(0, 0.03, (150, 3))
    w = fit_weights(R, 2 * R[:, 0] - R[:, 1])
    assert w.min() >= 0
    assert w.sum() == pytest.approx(1.0)
    assert w[0] == pytest.approx(1.0, abs=1e-6)


# ---------- inference helpers ----------

def test_placebo_p_value_formula():
    gap = np.array([-10.0, 1.0])
    placebos = np.array([[2.0, -3.0], [-4.0, 0.5], [11.0, 1.0], [1.0, 2.0]])
    p = placebo_p_values(gap, placebos)
    # Day 1: one placebo (11) at least as extreme as 10 -> (1 + 1) / 5.
    # Day 2: three placebos (3, 1, 2) at least as extreme as 1 -> (3 + 1) / 5.
    np.testing.assert_allclose(p, [0.4, 0.8])
    assert np.isnan(placebo_p_values(gap, np.empty((0, 2)))).all()


def test_longest_run_and_paths():
    assert longest_run([0.5, 0.05, 0.08, 0.2, 0.01, 0.02, 0.03, float("nan")]) == (3, 5, 7)
    assert longest_run([0.5, 0.6]) == (0, None, None)
    r = pd.Series([0.1, -0.1, 0.05])
    path = cumulative_path(r)
    assert path.iloc[0] == pytest.approx((np.exp(0.1) - 1) * 100)
    assert path.iloc[2] == pytest.approx((np.exp(0.05) - 1) * 100)


def test_donor_filters():
    idx = pd.date_range("2025-01-01", periods=40, freq="D")
    rng = np.random.default_rng(3)
    win = pd.DataFrame({
        "AAAUSDT": 10 * np.exp(np.cumsum(rng.normal(0, 0.03, 40))),
        "USDCUSDT": 1 + rng.normal(0, 1e-4, 40),
        "QUIETUSDT": 5 * np.exp(np.cumsum(rng.normal(0, 0.001, 40))),
        "AAAUPUSDT": 3 * np.exp(np.cumsum(rng.normal(0, 0.09, 40))),
    }, index=idx)
    assert is_eligible_donor("AAAUSDT", win)
    assert not is_eligible_donor("USDCUSDT", win)      # pegged
    assert not is_eligible_donor("QUIETUSDT", win)     # below the volatility floor
    assert not is_eligible_donor("AAAUPUSDT", win)     # leveraged wrapper
    assert not is_eligible_donor("AAAUSDT", win, extra_exclude={"AAA"})


# ---------- end to end on the planted panel ----------

def test_weights_are_a_long_only_basket(planted):
    _, res = planted
    w = res["weights"]
    assert res["ok"]
    assert (w >= 0).all()
    assert w.sum() == pytest.approx(1.0)
    assert not {"USDCUSDT", "C01UPUSDT", "FLATUSDT", "TGTUSDT"} & set(w.index)


def test_planted_effect_is_recovered_and_significant(planted):
    panel, res = planted
    truth = panel.true_gap(res["horizon"])
    assert truth == pytest.approx(-17.95, abs=0.05)
    assert res["event_move"] == pytest.approx(truth, abs=4.0)
    assert res["event_move"] == pytest.approx(res["raw_move"] - res["market_move"])
    assert res["p_value"] <= 0.05
    assert res["visible_p"] <= 0.05
    assert summarize(res)["confidence"] == "strong"


def test_no_event_is_not_flagged(null):
    _, res = null
    assert abs(res["event_move"]) < 5.0
    assert res["p_value"] > 0.2
    assert res["placebo_count"] == 60
    assert 1 / (res["placebo_count"] + 1) <= res["p_value"] <= 1.0


def test_twin_is_identical_with_and_without_effect(planted, null):
    # The twin is fitted on pre-event data only, so the post-event shift cannot leak into it.
    pd.testing.assert_series_equal(planted[1]["weights"], null[1]["weights"])
    pd.testing.assert_series_equal(planted[1]["post_twin"], null[1]["post_twin"])


def test_bad_inputs_fail_cleanly():
    panel = make_panel(n_donors=8, seed=5, distractors=False)
    res = run_event(panel.prices, panel.target, panel.event_date)
    assert not res["ok"] and "Too few" in res["reason"]
    assert not run_event(panel.prices, "NOPE", panel.event_date)["ok"]
    assert not run_event(panel.prices, panel.target, "2030-01-01")["ok"]


def test_timezone_aware_index_matches_naive():
    panel = make_panel(effect=-0.20, seed=11)
    utc = panel.prices.tz_localize("UTC")
    a = run_event(panel.prices, panel.target, "2025-10-01", placebos=False)
    b = run_event(utc, panel.target, "2025-10-01", placebos=False)
    assert a["event_move"] == pytest.approx(b["event_move"])
    assert np.isnan(a["p_value"])
