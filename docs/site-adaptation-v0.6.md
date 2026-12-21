# v0.6 — measured site-history learning curve (retrospective)

## Frozen design
[v0.6 protocol](../data/benchmarks/v06_site_adaptation_protocol.json), commit `703ecb455397f104a206c7c514738630dd896597` before running the site-history study. All four archived target states ME/NH/CT/RI were previously examined in v0.4/v0.5. This is a retrospective, chronologically separated within-facility diagnostic, **not an untouched external test**, forecast or compliance system.

Re-use unchanged DE 2023 partial-pool model and DE calibration. Adapt point model on available target-site labels in first 7, 30 or 90 calendar days from Jan 1 2024 (not a fixed number of observations). Site adaptation needs at least 100 rows; otherwise keep unchanged global prediction, explicitly flagged. Test always July–December 2024; local interval and local feature-only kNN calibration fixed April–June. The 21 sites supply 186,123 eligible source rows, 105,637 test rows and a common separate 43,767 calibration observations. The latter is a substantial additional label budget, not included in the 7/30/90-day point-learning budget. More localized label availability, missing operating hours and seasonal shifts matter.

| Calendar days | Adaptation observations | Sites with >=100 adaptation rows | Fraction of eval rows adapted |
|---:|---:|---:|---:|
| 7 | 3,019 | 12 / 21 | 75.43% |
| 30 | 12,878 | 14 / 21 | 85.78% |
| 90 | 36,421 | 14 / 21 | 85.78% |

Point methods: common global baseline; site mean shrinkage to DE mean; offset shrinkage of observed residuals; affine residual correction using standardized base prediction (fixed scale 0.03), ridge penalty 500 for both correction coefficients. No tuning on evaluation labels. Clip adapted predictions to zero and 1.25 maximum of DE training or site adaptation labels; numerical guard only. Mean, offset and affine use same adaptation data. All points scored including fallbacks.

Site support: within site and reported unit type, robust scaled three log features from adaptation observations, 20th nearest neighbor; thresholds at P90 of feature-only scores on April–June with min 100 type-calibration rows. Compare offset-warning policies with global and local support using same site symmetric interval, then local support with site tail guard. Tail guard signed residual interval protects upper side using at least 30 high calibration observations. Missing calibration/fit/support triggers abstention; no interval imputed. Baseline global symmetric and tail guard as v0.5. High is fixed DE training P90 0.074 lb/MMBtu, not regulatory.

## Chronological evaluation
RMSE lb/MMBtu, common 105,637 evaluation rows, including fallbacks.

| Days | Site mean | Offset | Affine |
|---:|---:|---:|---:|
| 0 (global) | .015776 | .015776 | .015776 |
| 7 | .016333 | .014442 | .014428 |
| 30 | .014934 | .013719 | .013695 |
| 90 | .014023 | .013544 | .013440 |

90-day offset improves all-row RMSE 14.15%, affine 14.81%; offset MAE .004112 vs .008125 (49.4% lower). Equal-facility mean site RMSE improves .021203 to .018719 for offset. Offset improves all four state RMSE; high MAE barely improves (.118158 to .117004), evidencing unresolved high rates. Site-mean 7-day model is worse than global. This is evidence for modest point-model adaptation, not model selection for a new fleet.

## Warning limitations
The 833 historical-high test observations are rare (0.79%). Global symmetric: 36.59% nonabstention, no supported-high alerts; all 31 supported high classified low-risk. 90-day site symmetric with local support increases retention to 74.15% but all 14 supported high wrongly classified low-risk; no alerts, supported coverage 88.28%. Smaller intervals are not automatically safer. At 30 days local symmetric retention 76.89%, not monotone with increasing history.

Primary 90-day offset/site-tail-local-support: only one facility satisfies adaptation, calibration and high-tail count requirements for a finite interval (6,128 evaluation rows). 4,597 nonabstained alerts, one supported high alert, 832/833 high observations abstained. No low-risk classifications and overall nonabstention 4.35%. Supported coverage 9.62%, precision 0.0218%. Zero false reassurance all-high is **not** satisfactory when nearly all high cases abstain. Four gates failed, one insufficient (only 1 supported high), one passed. No deployment selection, no extrapolated coverage or causal claims. Calibration requirements should not be weakened post-hoc; next study should target high-event sampling, hierarchical transfer calibration, and prospective state/facility splits.

## Verification
33 local regression/tail/transfer/external tests passed; the independent audit checks all 1,056,370 point records, 1,162,007 warning records and 316,911 support records and recomputes compact summaries. All 105,637 global point predictions and source keys match the v0.5 hosted artifact at strict numerical tolerance; v0.6 is not a different baseline. [Compact evidence](../results/evidence-v0.6) and [separate Actions replay](../.github/workflows/site-adaptation-v06.yml). Research failure is distinct from software verification.

Hosted [run 50822820189](https://github.com/Open-Energy-Methods/TurbineEmissionsBench/actions/runs/50822820189) and baseline run 50822820230 both passed. Downloaded result artifact 17448400015 SHA-256 verified; independent comparison at strict rtol 1e-8/atol 1e-10 passed all 1,056,370 point, 1,162,007 warning and 316,911 support rows, all discrete keys and decisions exactly. [CI verification record](../results/evidence-v0.6/ci_verification.json); [v0.5 baseline replay](../results/evidence-v0.6/baseline_verification.json) max absolute point difference exactly zero. The research policy remains failed, not qualified for monitoring.
