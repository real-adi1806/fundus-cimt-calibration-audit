"""
Paper B: decision curves for the retinal CIMT calibration audit.

Run from the repository root, after python run_all.py:   python decision-curves/dca_paper_b.py
Writes decision-curves/results.json and decision-curves/curves.npz (read by make_figures_b.py).

1. Rebuilds model A (age, sex) and model B (age, sex, 2,048 ResNet-50 features)
   with the paper's own fitting code, imported read-only from
   src/calibration_audit.py, on the inputs run_all.py writes.
   Stops unless the paper's headline numbers come back (AUC 0.8947, O/E 0.719 ...).
2. Decision curves on the pooled held-out split (n = 300, prevalence 0.50) for the
   raw predictions and every correction the paper reports, plus treat all / none.
3. Bootstrap (2,000 resamples of the 300 patients) for the difference in net
   benefit between each corrected version and the raw one, per threshold and
   averaged over the pre-stated band.
4. Secondary: the same comparison carried to the screening prevalences the paper
   simulates (0.05, 0.10, 0.20), by reweighting held-out cases and non-cases.
"""
import hashlib
import importlib.util
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import netbenefit as nb  # noqa: E402

REPO = os.path.dirname(HERE)  # the repository root
INPUTS = REPO  # run_all.py writes baseline_oof_predictions.csv and features/ here; read only
FEATURES_MD5 = "e1c3c1ac9d65ff6a635f333ec06094e2"
OOF_MD5 = "2099dd6edd3112d9fa12e3b340d03181"

SEED = 42
N_BOOT = 2000
THRESHOLDS = np.round(np.arange(0.01, 1.00, 0.01), 2)          # full range, 99 points
BAND = (0.10, 0.50)                                           # justified in METHODS.md
SCREEN_PREVS = (0.05, 0.10, 0.20)
__import__("warnings").filterwarnings("ignore", category=FutureWarning)   # sklearn penalty=None notice


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_audit_module():
    spec = importlib.util.spec_from_file_location(
        "calibration_audit", os.path.join(REPO, "src", "calibration_audit.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_inputs():
    oof = os.path.join(INPUTS, "baseline_oof_predictions.csv")
    feat = os.path.join(INPUTS, "features", "patient_features_mean.npy")
    pids = os.path.join(INPUTS, "features", "patient_ids.csv")
    # A different machine can produce image features that differ in the last bits, so a
    # checksum mismatch is reported, not fatal. The hard stop is the reproduction check below.
    if md5(oof) != OOF_MD5:
        print("NOTE: baseline_oof_predictions.csv differs from the recorded 23 Oct 2026 file")
    if md5(feat) != FEATURES_MD5:
        print("NOTE: image features differ from the recorded 23 Oct 2026 file")
    df = pd.read_csv(oof)
    X_img = np.load(feat).astype(np.float32)
    order = pd.read_csv(pids)
    assert (order["patient_id"].values == df["patient_id"].values).all(), "row order differs"
    assert X_img.shape[0] == len(df)
    return df.rename(columns={"True_age": "age", "gender": "sex"}), X_img


# ---------------------------------------------------------------------------
# corrections, each a function of the raw prediction and the target data
# ---------------------------------------------------------------------------

def expit(x):
    return 1 / (1 + np.exp(-x))


def prior_shift(lo, src_prev, tgt_prev):
    return expit(lo + np.log(tgt_prev / (1 - tgt_prev)) - np.log(src_prev / (1 - src_prev)))


def intercept_refit(lo, y, w=None):
    """Recalibration in the large: solve sum w*(expit(lo + a) - y) = 0 (slope held at 1)."""
    w = np.ones(len(y)) if w is None else w
    target = (w * y).sum()
    a = brentq(lambda a: (w * expit(lo + a)).sum() - target, -25, 25, xtol=1e-12)
    return expit(lo + a), a


def logistic_recal(lo, y, w=None, max_iter=100, tol=1e-12):
    """
    Intercept and slope refit: y ~ a + b*logit(p), unpenalised maximum likelihood
    (paper section 4.4). Solved by Newton-Raphson rather than lbfgs: on the point
    estimate the two agree to 2e-9 in every prediction, but lbfgs at tol 1e-10
    stopped early with a line-search warning on at least one bootstrap resample,
    and Newton either converges to the exact optimum or raises.
    """
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
    X1 = np.column_stack([np.ones(len(lo)), lo])
    beta = np.zeros(2)
    for _ in range(max_iter):
        mu = expit(X1 @ beta)
        grad = X1.T @ (w * (y - mu))
        hess = (X1 * (w * mu * (1 - mu))[:, None]).T @ X1
        step = np.linalg.solve(hess, grad)
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            return expit(X1 @ beta), float(beta[0]), float(beta[1])
    raise RuntimeError("logistic recalibration did not converge")


def versions_on_target(lo_by_model, y, src_prev, w=None):
    """All prediction versions the paper reports, derived from the target set (y, w)."""
    tgt = (y * (1 if w is None else w)).sum() / (len(y) if w is None else w.sum())
    out = {}
    for m, lo in lo_by_model.items():
        out[m + " raw"] = expit(lo)
        out[m + " prior shift"] = prior_shift(lo, src_prev, tgt)
        out[m + " intercept refit"] = intercept_refit(lo, y, w)[0]
        if m == "A":
            out[m + " logistic recal"] = logistic_recal(lo, y, w)[0]
    return out


def band_mask(thr):
    return (thr >= BAND[0] - 1e-9) & (thr <= BAND[1] + 1e-9)


def summarise_diff(boot_diff, point_diff, thr):
    """Per-threshold point and percentile CI, and the band average with its CI."""
    lo, hi = np.percentile(boot_diff, [2.5, 97.5], axis=0)
    bm = band_mask(thr)
    band_boot = boot_diff[:, bm].mean(axis=1)
    full_boot = boot_diff.mean(axis=1)
    return {
        "per_threshold": {"%.2f" % t: {"diff": float(d), "lo": float(a), "hi": float(b)}
                          for t, d, a, b in zip(thr, point_diff, lo, hi)},
        "band_mean": {"diff": float(point_diff[bm].mean()),
                      "lo": float(np.percentile(band_boot, 2.5)),
                      "hi": float(np.percentile(band_boot, 97.5))},
        "full_range_mean": {"diff": float(point_diff.mean()),
                            "lo": float(np.percentile(full_boot, 2.5)),
                            "hi": float(np.percentile(full_boot, 97.5))},
        "thresholds_ci_above_0": [float(t) for t in thr[lo > 0]],
        "thresholds_ci_below_0": [float(t) for t in thr[hi < 0]],
        "lo": lo, "hi": hi,
    }


def main():
    t0 = time.time()
    ca = load_audit_module()
    df, X_img = load_inputs()
    y = df["label"].values.astype(int)
    A = df[["age", "sex"]].values.astype(np.float64)
    B = np.hstack([A, X_img]).astype(np.float64)
    tr = df["group"].values == 1
    te = ~tr
    src_prev = y[tr].mean()
    yy = y[te]

    # ---- 1. rebuild the paper's held-out predictions with its own code ----
    C_A = ca.pick_C(A[tr], y[tr], n_cov=0)
    C_B = ca.pick_C(B[tr], y[tr], n_cov=2)
    pA = ca.fit_predict(A[tr], y[tr], A[te], C=C_A, n_cov=0)
    pB = ca.fit_predict(B[tr], y[tr], B[te], C=C_B, n_cov=2)
    lo = {"A": ca._logit(pA), "B": ca._logit(pB)}

    expected = json.load(open(os.path.join(REPO, "expected-output", "calibration_audit_result.json")))
    eA = expected["experiment_A"]["A age+sex|pooled"]
    eB = expected["experiment_A"]["B age+sex+image|pooled"]
    eC = expected["experiment_C"]
    rA, rB = ca.evaluate(yy, pA), ca.evaluate(yy, pB)
    v0 = versions_on_target(lo, yy, src_prev)
    repro = {
        "A_auc": (rA["auc"], eA["auc"]), "A_OE": (rA["OE"], eA["OE"]),
        "A_cal_intercept": (rA["cal_intercept"], eA["cal_intercept"]),
        "A_brier": (rA["brier"], eA["brier"]),
        "A_prior_shift_brier": (ca.evaluate(yy, v0["A prior shift"])["brier"],
                                eC["A age+sex|(a) prior shift"]["brier"]),
        "A_intercept_refit_brier": (ca.evaluate(yy, v0["A intercept refit"])["brier"],
                                    eC["A age+sex|(b) intercept refit"]["brier"]),
        "A_logistic_recal_stable_ECE": (ca.ece(yy, v0["A logistic recal"]), 0.0546),
        "B_C": (C_B, eB["C"]), "B_auc": (rB["auc"], eB["auc"]), "B_OE": (rB["OE"], eB["OE"]),
        "B_brier": (rB["brier"], eB["brier"]),
        "B_prior_shift_brier": (ca.evaluate(yy, v0["B prior shift"])["brier"],
                                eC["B age+sex+image|(a) prior shift"]["brier"]),
        "n_heldout": (len(yy), 300), "prev_heldout": (yy.mean(), 0.5),
    }
    print("REPRODUCTION against expected-output/calibration_audit_result.json (21 Oct 2026 run)")
    worst = 0.0
    for k, (got, want) in repro.items():
        tol = 5e-4 if k == "A_logistic_recal_stable_ECE" else 1e-6   # 0.0546 is printed to 4 dp
        d = abs(got - want)
        worst = max(worst, d if tol == 1e-6 else 0)
        print("  %-30s got %.10f  paper %.10f  |diff| %.2e  %s" % (k, got, want, d, "OK" if d <= tol else "FAIL"))
        assert d <= tol, "did not reproduce %s" % k
    tgt = yy.mean()
    print("  all reproduced. Shift applied by the prior correction: %+.4f (paper: -1.0019)" %
          (np.log(tgt / (1 - tgt)) - np.log(src_prev / (1 - src_prev))))

    # ---- 2. decision curves on the held-out split ----
    thr = THRESHOLDS
    names = list(v0.keys())
    curves = {k: nb.net_benefit_binary(yy, v0[k], thr) for k in names}
    treat_all = nb.net_benefit_treat_all_binary(yy, thr)
    zero_cross = float(thr[np.argmin(np.abs(treat_all))])
    assert abs(nb.net_benefit_treat_all_binary(yy, [yy.mean()])[0]) < 1e-12, "treat all must be 0 at prevalence"

    # ---- 3. bootstrap ----
    comparisons = [("A prior shift", "A raw"), ("A intercept refit", "A raw"),
                   ("A logistic recal", "A raw"), ("A intercept refit", "A prior shift"),
                   ("B prior shift", "B raw"), ("B intercept refit", "B raw"), ("B raw", "A raw")]
    rng = np.random.default_rng(SEED)
    n = len(yy)
    boot = {k: np.empty((N_BOOT, len(thr))) for k in names}
    boot_all = np.empty((N_BOOT, len(thr)))
    for b in range(N_BOOT):
        idx = rng.integers(0, n, n)
        yb = yy[idx]
        vb = versions_on_target({m: l[idx] for m, l in lo.items()}, yb, src_prev)
        for k in names:
            boot[k][b] = nb.net_benefit_binary(yb, vb[k], thr)
        boot_all[b] = nb.net_benefit_treat_all_binary(yb, thr)
    diffs = {}
    for a, b_ in comparisons:
        diffs["%s minus %s" % (a, b_)] = summarise_diff(boot[a] - boot[b_], curves[a] - curves[b_], thr)
    model_vs_all = {k: summarise_diff(boot[k] - np.maximum(boot_all, 0), curves[k] - np.maximum(treat_all, 0), thr)
                    for k in ("A raw", "A prior shift", "A intercept refit")}

    # flag counts at the manuscript's 0.50 threshold
    at50 = {k: {"flagged_per_100": float(100 * (v0[k] >= 0.5).mean()),
                "true_pos_per_100": float(100 * ((v0[k] >= 0.5) & (yy == 1)).mean()),
                "false_pos_per_100": float(100 * ((v0[k] >= 0.5) & (yy == 0)).mean()),
                "net_benefit": float(curves[k][np.isclose(thr, 0.5)][0])} for k in names}

    # ---- 4. secondary: screening prevalences by reweighting cases and non-cases ----
    pos_i, neg_i = np.where(yy == 1)[0], np.where(yy == 0)[0]

    def screening_curves(lo_A, ycur, prev):
        w = np.where(ycur == 1, prev / ycur.sum(), (1 - prev) / (1 - ycur).sum())
        vers = {"A raw": expit(lo_A),
                "A prior shift": prior_shift(lo_A, src_prev, prev),
                "A intercept refit": intercept_refit(lo_A, ycur, w)[0],
                "A logistic recal": logistic_recal(lo_A, ycur, w)[0]}
        out = {}
        for k, pv in vers.items():
            pos = pv[None, :] >= thr[:, None]
            out[k] = nb.net_benefit_from_rates(prev, pos[:, ycur == 1].mean(axis=1),
                                               pos[:, ycur == 0].mean(axis=1), thr)
        out["treat all"] = prev - (1 - prev) * nb.threshold_odds(thr)
        return out

    screening = {}
    rng2 = np.random.default_rng(SEED + 1)
    for prev in SCREEN_PREVS:
        pt = screening_curves(lo["A"], yy, prev)
        bs = {k: np.empty((N_BOOT, len(thr))) for k in pt}
        for b in range(N_BOOT):
            idx = np.concatenate([rng2.choice(pos_i, len(pos_i)), rng2.choice(neg_i, len(neg_i))])
            cb = screening_curves(lo["A"][idx], yy[idx], prev)
            for k in cb:
                bs[k][b] = cb[k]
        best_pt = np.maximum(pt["treat all"], 0)
        best_bs = np.maximum(bs["treat all"], 0)
        screening["%.2f" % prev] = {
            "curves": {k: v.tolist() for k, v in pt.items()},
            "diffs": {"%s minus A raw" % k: {kk: vv for kk, vv in
                      summarise_diff(bs[k] - bs["A raw"], pt[k] - pt["A raw"], thr).items()
                      if kk not in ("lo", "hi")}
                      for k in ("A prior shift", "A intercept refit", "A logistic recal")},
            "minus_best_default": {k: {kk: vv for kk, vv in
                                   summarise_diff(bs[k] - best_bs, pt[k] - best_pt, thr).items()
                                   if kk not in ("lo", "hi")}
                                   for k in ("A raw", "A prior shift", "A intercept refit", "A logistic recal")},
            "_lo_hi": {k: summarise_diff(bs[k] - bs["A raw"], pt[k] - pt["A raw"], thr)
                       for k in ("A prior shift", "A intercept refit", "A logistic recal")},
        }

    # ---- write ----
    def clean(d):
        return {k: v for k, v in d.items() if k not in ("lo", "hi")}

    res = {
        "what": "Paper B decision curves. Every number from dca_paper_b.py run on the data.",
        "run_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "inputs": {"oof_csv_md5": OOF_MD5, "features_md5": FEATURES_MD5, "inputs_dir": "repository root",
                   "fitting_code": "src/calibration_audit.py"},
        "reproduction": {k: {"got": float(g), "paper": float(w)} for k, (g, w) in repro.items()},
        "n": int(n), "events": int(yy.sum()), "prevalence": float(yy.mean()),
        "source_prevalence": float(src_prev),
        "prior_shift_logit": float(np.log(yy.mean() / (1 - yy.mean())) - np.log(src_prev / (1 - src_prev))),
        "thresholds": thr.tolist(), "band": list(BAND), "n_boot": N_BOOT, "seed": SEED,
        "treat_all_zero_crossing_threshold": zero_cross,
        "curves": {k: v.tolist() for k, v in curves.items()},
        "treat_all": treat_all.tolist(),
        "differences": {k: clean(v) for k, v in diffs.items()},
        "model_minus_best_default": {k: clean(v) for k, v in model_vs_all.items()},
        "at_threshold_0.50": at50,
        "risk_by_outcome": {k: {"mean_pred_noncases": float(v0[k][yy == 0].mean()),
                                "mean_pred_cases": float(v0[k][yy == 1].mean()),
                                "discrimination_slope": float(v0[k][yy == 1].mean() - v0[k][yy == 0].mean()),
                                "median_pred_noncases": float(np.median(v0[k][yy == 0])),
                                "median_pred_cases": float(np.median(v0[k][yy == 1]))}
                            for k in names},
        "screening_reweighted": {k: {kk: vv for kk, vv in v.items() if kk != "_lo_hi"}
                                 for k, v in screening.items()},
        "runtime_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(res, f, indent=1)
    np.savez(os.path.join(HERE, "curves.npz"), thr=thr, y=yy, treat_all=treat_all,
             **{"curve__" + k: v for k, v in curves.items()},
             **{"pred__" + k: v for k, v in v0.items()},
             **{"difflo__" + k: v["lo"] for k, v in diffs.items()},
             **{"diffhi__" + k: v["hi"] for k, v in diffs.items()},
             **{"scr%s__%s" % (p, k): np.asarray(v) for p, s in screening.items()
                for k, v in s["curves"].items()},
             **{"scrlo%s__%s" % (p, k): v["lo"] for p, s in screening.items() for k, v in s["_lo_hi"].items()},
             **{"scrhi%s__%s" % (p, k): v["hi"] for p, s in screening.items() for k, v in s["_lo_hi"].items()})

    # ---- console summary ----
    print("\nheld-out n=%d, events %d, treat-all crosses zero at t=%.2f" % (n, yy.sum(), zero_cross))
    for k, v in diffs.items():
        bmn, fr = v["band_mean"], v["full_range_mean"]
        print("  %-38s band %.2f-%.2f mean dNB %+.4f [%+.4f, %+.4f]   full range %+.4f [%+.4f, %+.4f]"
              % (k, BAND[0], BAND[1], bmn["diff"], bmn["lo"], bmn["hi"], fr["diff"], fr["lo"], fr["hi"]))
        print("  %-38s CI above 0 at: %s" % ("", v["thresholds_ci_above_0"]))
        print("  %-38s CI below 0 at: %s" % ("", v["thresholds_ci_below_0"]))
    for k, v in at50.items():
        print("  at t=0.50 %-22s flagged %5.1f/100  TP %5.1f  FP %5.1f  NB %.4f"
              % (k, v["flagged_per_100"], v["true_pos_per_100"], v["false_pos_per_100"], v["net_benefit"]))
    for p, s in screening.items():
        for k, v in s["diffs"].items():
            bmn = v["band_mean"]
            print("  screening prev %s %-32s band mean dNB %+.4f [%+.4f, %+.4f]  CI<0 at %s"
                  % (p, k, bmn["diff"], bmn["lo"], bmn["hi"], v["thresholds_ci_below_0"][:12]))
        for k, v in s["minus_best_default"].items():
            bmn = v["band_mean"]
            print("  screening prev %s %-20s minus best default: band mean %+.4f [%+.4f, %+.4f]"
                  "  CI>0 at %s  CI<0 at %s"
                  % (p, k, bmn["diff"], bmn["lo"], bmn["hi"], v["thresholds_ci_above_0"],
                     v["thresholds_ci_below_0"][:8]))
    print("runtime %.1f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
