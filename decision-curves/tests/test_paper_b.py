"""
Checks on the decision-curve outputs. Run after dca_paper_b.py, from the repository root:
    python -m pytest decision-curves/tests -q -p no:cacheprovider
"""
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import netbenefit as nb  # noqa: E402

R = json.load(open(os.path.join(HERE, "results.json")))
D = np.load(os.path.join(HERE, "curves.npz"))


def test_paper_numbers_reproduced():
    for k, v in R["reproduction"].items():
        tol = 5e-4 if k == "A_logistic_recal_stable_ECE" else 1e-6
        assert abs(v["got"] - v["paper"]) <= tol, k


def test_treat_all_crosses_zero_at_prevalence():
    y = D["y"]
    assert y.mean() == 0.5
    assert nb.net_benefit_treat_all_binary(y, [0.5])[0] == pytest.approx(0, abs=1e-12)
    assert R["treat_all_zero_crossing_threshold"] == 0.5


def test_curves_recompute_from_saved_predictions():
    thr, y = D["thr"], D["y"]
    for k in R["curves"]:
        assert np.allclose(nb.net_benefit_binary(y, D["pred__" + k], thr), R["curves"][k], atol=1e-12)


def test_prior_shift_is_a_change_of_cutoff_on_the_raw_score():
    # The prior shift adds a constant s to every logit, so "shifted p >= t" is the same rule as
    # "raw p >= expit(logit(t) - s)". Net benefit at t for the shifted model must therefore equal
    # the raw model's TP and FP counts at that moved cutoff, weighted at the ORIGINAL t.
    y = D["y"]
    raw, shifted = D["pred__A raw"], D["pred__A prior shift"]
    s = R["prior_shift_logit"]
    for t in (0.1, 0.2, 0.3, 0.5, 0.7):
        t_raw = 1 / (1 + np.exp(-(np.log(t / (1 - t)) - s)))
        pos_raw = raw >= t_raw - 1e-9
        tp, fp = (pos_raw & (y == 1)).sum(), (pos_raw & (y == 0)).sum()
        expect = tp / len(y) - fp / len(y) * t / (1 - t)
        assert nb.net_benefit_binary(y, shifted, [t])[0] == pytest.approx(expect, abs=1e-12)


def test_auc_unchanged_by_corrections():
    from sklearn.metrics import roc_auc_score
    y = D["y"]
    base = roc_auc_score(y, D["pred__A raw"])
    for v in ("A prior shift", "A intercept refit", "A logistic recal"):
        assert roc_auc_score(y, D["pred__" + v]) == pytest.approx(base, abs=1e-12)


def test_band_interval_contains_point():
    for k, v in R["differences"].items():
        b = v["band_mean"]
        assert b["lo"] <= b["diff"] <= b["hi"], k
