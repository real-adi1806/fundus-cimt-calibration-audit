# Decision curves for the calibration audit

The main audit shows that the benchmark's case-mix shift leaves AUC unchanged while the predicted risks become badly miscalibrated, and that a prevalence-only correction fixes most of it. This folder asks whether that matters for decisions: does correcting the risks change who would be sent for further testing, and is the change worth having?

**Not a medical device. Not for clinical use.**

## Results

Model A (age and sex), pooled held-out split: 300 patients, 150 with thickened CIMT. Net benefit is true positives per patient minus false positives per patient weighted by the threshold odds. The summary band, thresholds 0.10 to 0.50, was set in the script before any curve was computed. It is our choice, not a clinical standard.

| Version of model A | Net benefit over the raw model, mean over the band (95% CI) |
|---|---|
| Prior shift (needs only the target prevalence) | +0.043 (0.025 to 0.066) |
| Intercept refit on target labels (a ceiling) | +0.053 (0.030 to 0.079) |
| Intercept and slope refit on target labels (a ceiling) | +0.056 (0.031 to 0.085) |

- At a cut-off of 0.50 the raw model flags 76 of every 100 patients, 28 of them without thickened CIMT (net benefit 0.207). After the prior shift it flags 58, 14 of them without (0.303).
- Resampled to 10% prevalence, the raw model does worse than referring nobody at every threshold from 0.12 to 0.94.
- The image features add nothing here: model B minus model A is 0.0005 (-0.0013 to 0.0023).
- The corrections add a constant to every logit, so they do not change the ranking or the AUC. The gain comes from a stated threshold meaning what it says.

Every number is in `results.json`; the console output of the recorded run is in `run_output.txt`; methods are in `METHODS.md`.

## Run it

From the repository root, after `python run_all.py` has written `baseline_oof_predictions.csv` and `features/`:

```
pip install -r decision-curves/requirements.txt
python decision-curves/dca_paper_b.py        # under 10 seconds
python decision-curves/make_figures_b.py
python -m pytest decision-curves/tests -q
```

`dca_paper_b.py` imports `src/calibration_audit.py` unchanged and stops unless it reproduces the audit's recorded AUC, O/E, calibration intercept and Brier scores in `expected-output/calibration_audit_result.json`.

## Files

| File | What it is |
|---|---|
| `dca_paper_b.py` | Decision curves, bootstrap intervals (2,000 resamples), screening-prevalence reweighting |
| `netbenefit.py` | Net benefit, tested by hand-worked examples in `tests/` |
| `make_figures_b.py` | The figures in `figures/` |
