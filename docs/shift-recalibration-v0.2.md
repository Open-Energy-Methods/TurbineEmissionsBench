# v0.2 — annual distribution shift and label-lagged recalibration

## Research question and evidence boundary

Can an annually updated regression reduce the documented NOx performance deterioration of the frozen v0.1 model without introducing future-label leakage? This is a **retrospective** methodological comparison, not independent validation: the 2014–2015 observations were already examined in v0.1, and in an earlier TEY analysis. All complete historical years may be available at a year boundary; the original files lack exact timestamps, so no finer-grained availability or operational latency is claimed.

The source is UCI 551 (DOI 10.24432/C5WC95; CC BY 4.0), 36,733 observations from one turbine, with full ZIP/member identity checks as in v0.1. The source ZIP is not redistributed. The immutable [protocol registry](../data/benchmarks/v02_shift_protocol.json) records the source digest, earlier baseline commit, model families, descriptive trigger thresholds and block sizes. The protocol enumerates methods before the run, but does not constitute a prospective preregistration or an untouched holdout.

## Chronological design

For prediction year Y = 2013 (development), 2014 or 2015 (reused evaluation):

- Lagged baseline: fit all observations through Y−2; use the complete Y−1 as a held-out labeled calibration year. Regressors are identical to the v0.1 ridge and histogram gradient boosting implementations. Prediction only receives the historical labeled frame and current-year contemporaneous feature frame.
- Offset: add the calibration mean residual (actual minus predicted), limited to ± one training target IQR.
- Affine: center the calibration predictions at their mean, apply the same capped offset and calibration least-squares slope constrained to [0.5, 1.5]. Use a documented fallback scale for constant training targets. Predictions are clipped to nonnegative values.
- Gated offset: apply the offset when maximum feature Jensen–Shannon divergence (JSD, bits) is at least 0.1 or absolute past mean residual is at least 0.25 training target IQR. These are exploratory heuristics, not validated alarm thresholds.
- Expanding and last-year-only comparators use uncorrected models fit on all preceding years or just Y−1, respectively.
- Frozen v0.1: fit 2011–2013, score 2014/2015. Only in 2015 may the frozen model be offset-corrected by 2014 labels; in 2015 this is identical to the lagged offset method. The mean baseline is reproduced for reference.

No test targets enter fitting, calibrator estimation or gating. Feature and target drift is measured via reference quantile-bin JSD, empirical KS distance (no hypothesis tests), median shift normalized by IQR, and out-of-reference support. Current-year target drift is retrospective only. All target/year/method comparisons use identical observations and fixed training-P90 tail labels (2011–2012 for 2013; 2011–2013 for 2014–2015).

## Results

Pooled 2014–2015 RMSE in source units (mg/m³; reference conditions unresolved). Columns compare identical evaluation rows; lower is better.

| Strategy | CO ridge | CO boosting | NOx ridge | NOx boosting |
|---|---:|---:|---:|---:|
| Frozen v0.1 | 1.705 | 1.484 | 9.053 | 13.435 |
| Lagged | 1.706 | 1.465 | 9.074 | 13.562 |
| Lagged offset | 1.604 | 1.714 | 9.061 | 10.785 |
| Gated offset | 1.604 | 1.714 | 9.061 | 10.785 |
| Lagged affine | 1.611 | 1.719 | 8.647 | 10.455 |
| Expanding | 1.655 | 1.526 | 8.885 | 11.057 |
| Last-year-only | 1.742 | 1.711 | 8.982 | 10.453 |

The NOx nonlinear 2015 frozen model RMSE is 15.038; using 2014 labels alone for the offset reduces it to 7.923, and affine calibration to 6.786. The same offset/affine approaches worsen 2014 (11.849 lagged vs 13.097/13.212), demonstrating that adaptation is not a universal improvement. The pooled affine NOx ridge RMSE of 8.647 is lower than every tested nonlinear strategy, while nonlinear CO lagged RMSE is 1.465 and correction worsens it. These are observations, not a selected or validated deployment policy.

Tail detection also changes: pooled NOx boosting affine recall falls from 0.817 (lagged) to 0.647, while precision rises from 0.234 to 0.316; ridge affine recall falls from 0.332 to 0.208. Do not select only on RMSE. The feature gate fires for both pollutant/model combinations in each evaluation year, so gated offset provides no distinction from plain offset here. It cannot establish that the gate is useful.

Prior-year maximum feature JSD rises from 0.053 (2012 vs 2011) to 0.102 (2013 vs 2011–2012) and 0.256 (2014 vs 2011–2013). Retrospective 2014 NOx distribution JSD is 0.136 versus 2011–2012; 2015 is 0.166 versus 2011–2013. Neither marginal shifts nor residuals identify why NOx changed, or whether the underlying conditional relation shifted.

Paired within-year file-row block resampling (200 draws, 64 and 128 rows) is descriptive, not a confidence interval in this setting. Both block lengths give negative RMSE delta ranges for NOx boosting affine vs lagged (128 rows: −3.598 to −2.682), positive for CO boosting affine vs lagged (+0.223 to +0.289); ridge NOx offset ranges straddle zero. Full annual and pooled tail/bias/MAE results are available alongside all comparisons, not just favorable ones.

## Reproduction and verification

```sh
python -m pip install -r requirements.txt
python download_data.py
python -m pytest -q tests/test_shift_recalibration.py
python shift_recalibration.py
python audit_shift_recalibration.py
python verify_shift_replay.py
```

Local run: 8/8 new unit tests passed; the audit checked 637,444 prediction records across 88 annual slots, 30 pooled slots, 16 calibration parameter records and 60 distribution-shift records. It verified source row/target identity, training/calibration year provenance and annual/pooled score recomputation. Six frozen baseline target/model RMSE, MAE and bias rows reproduce v0.1 to within 5.0e−7 (the committed v0.1 summary was rounded). Compact local evidence is in [results/evidence-v0.2](../results/evidence-v0.2). The full prediction CSV is generated rather than committed. CI runs on Python 3.12 with pinned numerical packages, tests and audits, then compares the compact numeric tables to local evidence and uploads the complete result set.

### Hosted replay verified

[Annual recalibration CI](https://github.com/Open-Energy-Methods/TurbineEmissionsBench/actions/runs/50624517107) and [baseline CI](https://github.com/Open-Energy-Methods/TurbineEmissionsBench/actions/runs/50624517134) both succeeded for study commit `569977166570a8cd8358c6276d1f2d18aa31008c`. The [downloaded full artifact](https://github.com/Open-Energy-Methods/TurbineEmissionsBench/actions/runs/50624517107/artifacts/17364549874) matched GitHub's published ZIP digest; all eight member files (including 637,444 prediction records) were byte-identical to the local outputs. The downloaded predictions also passed the source/metric/chronology audit. The [durable verification record](../results/evidence-v0.2/ci_verification.json) includes the artifact and each member hash; the hosted ZIP expires on 20 March 2027, but can be regenerated with the pinned pipeline.

## Limits and next research step

The UCI measurements remain contemporaneous, not forecasts; no causal claims, proof of model transfer, emissions-compliance basis, measured H2 fraction, or physical calibration to Cantera NO. One turbine and only two previously seen evaluation years preclude a deployment recommendation. Next useful work: a documented search for a genuinely external, licensed labeled turbine dataset with harmonizable pollutant reference conditions; if none qualifies, investigate operating-regime robustness and uncertainty as explicitly exploratory on the UCI data.
