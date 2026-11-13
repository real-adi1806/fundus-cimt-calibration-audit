# Paper B: decision curve analysis, methods

Written 12 Nov 2026. Every number below comes from `dca_paper_b.py` run on the data
(`results.json`, console copy in `run_output.txt`). Nothing is typed by hand.

## Verdict

The prevalence correction improves net benefit, not only calibration. On the held-out
split (n = 300, prevalence 0.50) it adds 0.043 net benefit averaged over thresholds 0.10 to
0.50 (95% bootstrap CI 0.025 to 0.067). At the paper's simulated screening prevalence of
10%, the uncorrected model does worse than treating nobody from a threshold of 0.12 upward,
and the corrected model is better than both default strategies across the band. TESTED.

## Inputs, and proof they are the paper's

- Fitting code: `src/calibration_audit.py`, imported read-only
  (`pick_C`, `fit_predict`, `_logit`, `evaluate`, `ece`). No file in that repository was
  changed; bytecode writing was switched off so no cache file was added either.
- Data: the files `python run_all.py` writes at the repository root (recorded run: 23 Oct 2026):
  `baseline_oof_predictions.csv` md5 `2099dd6edd3112d9fa12e3b340d03181`,
  `features/patient_features_mean.npy` md5 `e1c3c1ac9d65ff6a635f333ec06094e2`. The script
  reports it if either hash differs; it stops only if the numbers below do not come back.
- Reproduced against `expected-output/calibration_audit_result.json` (21 Oct run), all to
  1e-6 or better, most to zero: model A AUC 0.8947111, O/E 0.7187762, calibration intercept
  -1.3242210, Brier 0.1889677; prior-shift Brier 0.1369913; intercept-refit Brier 0.1324235;
  model B C = 0.0001, AUC 0.8985333, O/E 0.7190428, Brier 0.1881853; prior shift -1.0019.
  The intercept-and-slope refit gives stable-sort ECE 0.05456 against the manuscript's 0.0546.

## Prediction versions compared

All on the pooled held-out split (groups 2 and 3, n = 300, 150 with thickened CIMT).

| version | what it is | needs target outcomes? |
|---|---|---|
| raw | model fitted on the training split (prevalence 0.7314) | no |
| prior shift | logit(p) + logit(0.50) - logit(0.7314), Saerens et al. | no, only the prevalence |
| intercept refit | logit(p) + a, a solved so mean prediction = observed rate | yes (ceiling) |
| intercept and slope refit | a + b logit(p), unpenalised maximum likelihood (manuscript section 4.4) | yes (ceiling) |

Model B (age, sex and image features) gets raw, prior shift and intercept refit, the three
versions the manuscript reports for it. The intercept-and-slope refit is solved by
Newton-Raphson; it matches scikit-learn's lbfgs to 2e-9 in every prediction on the point
estimate, but lbfgs stopped early with a line-search warning on at least one bootstrap
resample, so Newton (which converges or raises) is used throughout. The final run raised no
warning with warnings promoted to errors.

## Net benefit (Vickers and Elkin 2006)

A patient is classed positive ("refer") when predicted risk >= threshold t.

    NB(t)          = TP/n - FP/n x t/(1 - t)
    NB treat all   = prevalence - (1 - prevalence) x t/(1 - t)
    NB treat none  = 0

Treat all crosses zero exactly at t = prevalence = 0.50 (checked in code and in
`tests/test_paper_b.py`).

## Thresholds

- Full range: 0.01 to 0.99 in steps of 0.01 (99 points), all reported.
- Pre-stated band: 0.10 to 0.50. It was fixed in the script before the first decision
  curve was computed. Reasoning:
  - The manuscript's stated use is a fundus camera used for opportunistic screening
    (Introduction). It does not name the action a positive result triggers. The natural
    one is carotid ultrasound, the test that defines the label. ASSUMPTION, not stated in
    the manuscript.
  - Ultrasound is non-invasive, so a clinician would accept several unnecessary scans per
    thickened CIMT found. t = 0.10 means accepting up to 9 unnecessary scans per case found.
  - t = 0.50 means 1 to 1. It is the only cut-off the manuscript itself uses (section 4.5,
    "flags ... at a 0.50 threshold"). Declining an ultrasound for someone more likely than
    not to have the finding is implausible for a non-invasive test, so the band stops there.

## Uncertainty

2,000 bootstrap resamples of the 300 patients (seed 42). In each resample every
target-derived quantity is re-derived from that resample: the prior shift uses the
resample's prevalence, and both refits are refitted. Percentile 95% intervals are reported
for the difference in net benefit at each threshold, and for its mean over the band and
over the full range. The two refits are fitted and scored on the same patients, so their
net benefit is apparent (optimistic); they are ceilings, as in the paper. The prior shift
uses the target data only through its prevalence.

## Secondary: the paper's screening prevalences

Experiment D resamples the 300 patients to prevalences of 0.05, 0.10 and 0.20. Net benefit
is linear in the counts, so its expectation over that resampling is exactly

    NB(t, pi) = pi x TPR(t) - (1 - pi) x FPR(t) x t/(1 - t)

with TPR and FPR taken over the 150 held-out cases and 150 non-cases. This is what is
computed (no Monte Carlo error). The prior shift moves to the target pi; the two refits are
fitted with case weights pi/150 and non-case weights (1 - pi)/150. Intervals: 2,000
stratified bootstrap resamples (cases and non-cases resampled separately, seed 43). The
limitation is Experiment D's own: this changes the case mix, not what a case looks like.

## Results (all TESTED)

### Held-out split, prevalence 0.50 (Figure B1)

Mean difference in net benefit over the band 0.10 to 0.50, 95% bootstrap CI:

| comparison | band 0.10 to 0.50 | full range 0.01 to 0.99 |
|---|---|---|
| prior shift minus raw (model A) | +0.0434 (0.0248 to 0.0665) | +0.0703 (0.0410 to 0.1048) |
| intercept refit minus raw | +0.0528 (0.0298 to 0.0789) | +0.0711 (0.0401 to 0.1072) |
| intercept and slope refit minus raw | +0.0563 (0.0311 to 0.0855) | +0.0786 (0.0499 to 0.1143) |
| intercept refit minus prior shift | +0.0095 (0.0024 to 0.0179) | +0.0008 (-0.0029 to 0.0056) |
| prior shift minus raw (model B) | +0.0427 (0.0243 to 0.0653) | +0.0705 (0.0415 to 0.1050) |
| model B raw minus model A raw | +0.0005 (-0.0013 to 0.0023) | +0.0030 (-0.0040 to 0.0097) |

- Where the gain is real: the prior shift's per-threshold CI excludes zero at 0.19 and
  from 0.22 to 0.81 (and at isolated 0.03 and 0.04). From 0.05 to 0.18 the curves sit on
  top of each other and on treat all; no gain and no loss.
- Where the raw model is better: 0.96 to 0.99, where the corrected model flags nobody and
  the raw model still flags a few near-certain cases. No plausible use sits there.
- At the manuscript's 0.50 cut-off, per 100 patients: raw flags 76.0 (48.3 true, 27.7
  false positive), NB 0.207; prior shift flags 58.3 (44.3 true, 14.0 false), NB 0.303;
  intercept refit flags 53.3 (43.3 true, 10.0 false), NB 0.333.
- Averaged over the band, every version beats the better of treat all and treat none.
  Raw minus the better default: +0.066 (0.047 to 0.083); prior shift +0.110 (0.079 to
  0.137). Per threshold, the raw model's CI clears zero at 65 of the 99 thresholds, the
  prior shift's at 84.

### Screening prevalences (Figure B3)

Mean over the band of each version minus the better of treat all and treat none:

| prevalence | raw | prior shift | intercept refit |
|---|---|---|---|
| 0.05 | -0.256 (-0.284 to -0.226) | +0.011 (0.007 to 0.015) | +0.011 (0.007 to 0.016) |
| 0.10 | -0.191 (-0.219 to -0.162) | +0.036 (0.025 to 0.046) | +0.036 (0.027 to 0.045) |
| 0.20 | -0.076 (-0.100 to -0.050) | +0.092 (0.072 to 0.110) | +0.092 (0.073 to 0.110) |

At 10% prevalence the raw model's net benefit is 0.008 at t = 0.10, -0.080 at 0.20 and
-0.401 at 0.50, against 0.061, 0.051 and 0.023 after the prior shift. The raw model is
significantly worse than treating nobody from t = 0.12 (at 5%: from 0.06; at 20%: from 0.26).

### Predicted risk by outcome (Figure B2)

Mean predicted risk, non-cases then cases (difference = discrimination slope):
raw 0.517 and 0.874 (0.357); prior shift 0.342 and 0.759 (0.416); intercept refit 0.291 and
0.709 (0.418); intercept and slope refit 0.261 and 0.739 (0.477). The raw model puts most
non-cases above 0.5 (median 0.545).

## How to read the gain, and the medRxiv contrast

Both intercept corrections add a constant to every logit, so they never change the order of
patients. "Corrected risk >= t" is the same rule as "raw risk >= t*" with
logit(t*) = logit(t) + 1.0019; at t = 0.50, t* = 0.731. The gain in net benefit is therefore
the gain from applying a stated risk threshold to risks that mean what they say. A user who
knew to move the raw cut-off to 0.731 would get the same net benefit. `tests/test_paper_b.py`
checks this identity at five thresholds.

The medRxiv preprint cited in the brief (doi:10.64898/2026.10.23.26366103) found local
recalibration of a retinal model improved Brier score but lowered net benefit. That is not
what happens here: the correction improved both. This rests on one 300-patient split and on
resampling simulations; it is not evidence about any other model or dataset. That preprint
was not read for this analysis; its finding is quoted from the brief. UNVERIFIED.

## References

- Vickers AJ, Elkin EB. Decision curve analysis: a novel method for evaluating prediction
  models. Med Decis Making 2006;26:565-74. doi:10.1177/0272989X06295361
- Vickers AJ, Van Calster B, Steyerberg EW. Net benefit approaches to the evaluation of
  prediction models, molecular markers, and diagnostic tests. BMJ 2016;352:i6.
  doi:10.1136/bmj.i6
- Van Calster B, et al. Lancet Digit Health 2025;7(12):100916. PMID 41391983 (as cited in
  the brief; not re-read here).
- Saerens M, Latinne P, Decaestecker C. Adjusting the outputs of a classifier to new a
  priori probabilities: a simple procedure. Neural Comput 2002;14:21-41.
  doi:10.1162/089976602753284446
- medRxiv preprint doi:10.64898/2026.10.23.26366103 (Oct 2026), as cited in the brief.

The DOIs for Vickers 2006, Vickers 2016 and Saerens 2002 are from memory and were not
re-fetched on 12 Nov 2026; check them before submission.
