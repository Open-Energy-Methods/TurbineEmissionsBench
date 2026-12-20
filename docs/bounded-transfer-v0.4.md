# v0.4 — bounded, partially pooled, selective multi-state transfer

## Scope and locked design
EPA CAMPD reported NOx-rate (lb/MMBtu), not UCI concentration or gas-turbine combustor calibration. The [v0.4 frozen protocol](../data/benchmarks/v04_transfer_protocol.json) was committed at `93c675c55e328869ab164a079a0a858857611f2c`, before opening new-state data; the model implementation was exercised on Delaware and committed at `9fd165d72936a2b287345570f4d769ee2fb47ab4` before downloading the new-state result archive. These are retrospective public archived observations, not a prospective field trial. Maine and New Hampshire were chosen by manageable file sizes and availability from the same 2024 archive, not representativeness or measured outcomes. No model parameters, OOD thresholds, point bounds or interval radii learned from them. All variants are reported rather than choosing an operational winner after seeing the test.

Sources: [EDGI archived EPA 2023](https://doi.org/10.5281/zenodo.15059521), [2024](https://doi.org/10.5281/zenodo.15059567), [EPA data guide](https://www.epa.gov/system/files/documents/2022-07/CAMD%27s%20Power%20Sector%20Emissions%20Data%20Guide%20-%2007182022.pdf). Original MD5 verified against publisher, SHA-256 receipts retained. New-state [acquisition run](https://github.com/Open-Energy-Methods/TurbineEmissionsBench/actions/runs/50626761363) artifact 17366655901, ZIP SHA-256 `61dc7b7152fd220fc7401e0ddcc81eabea3c359f1613abacf1ad9e9f8016395b`. The two downloaded files were 15,453,587 and 26,571,292 bytes; verified SHA-256 in the evidence directory. Raw CSVs are fetched, not committed. Strict v0.3 eligibility unchanged except state validation is parameterized: primary Pipeline Natural Gas, reported turbine or combined cycle, full hour, measured NOx rate and heat input, no associated stack, positive finite load/heat and nonnegative finite NOx rate. Primary fuel is a reported attribute, not known hourly composition. Combined-cycle units are not necessarily isolated turbine measurements.

| Source | Raw rows | Eligible |
|---|---:|---:|
| Delaware 2023 | 184,008 | 17,703 |
| Delaware 2024 | 184,464 | 18,024 |
| Maine 2024 | 70,272 | 27,862 |
| New Hampshire 2024 | 118,584 | 14,595 |
| Total | 557,328 | 78,184 |

Train Delaware January–September 2023 (15,040); interval/threshold calibration October–December 2023 (2,663). Development diagnostics retain the previously examined Delaware 2024 temporal and five leave-facility-out folds. In facility holdouts, held sites excluded from training **and** calibration. New states evaluated with the same full Delaware 2023 model, no new-state model adaptation. Five new facilities, nine reported units, 42,457 new test rows. State-prefixed facility IDs protect against accidental ID collisions.

## Models and assumptions

Common predictors from v0.3: log1p load, heat input, heat rate, and combined-cycle indicator. No dates, NOx mass, CO2 or target-derived features. Heat input is contemporaneous and denominator of the endpoint. Mean and direct HGB baseline; bounded ridge/HGB and partially pooled ridge learn logit(y/B), clipped to [0.001, 0.999] in normalized training target space. B = 1.25 × maximum *training* label only; prediction is B sigmoid(z). This is a declared **empirical numerical guard**, not a physical upper bound or regulatory limit. No mechanistic relation or monotonic engine constraint established. Intervals may extend above B; one Delaware test label exceeds its training point cap, showing why a data-derived cap cannot be presumed to bound the actual emissions. All observations retained.

Partial pooling: standardized feature slopes, global intercept, regularized per-facility logit intercept deviations. Ridge penalties 10 for global slopes and 500 for site effects; intercept unpenalized. This is penalized site-effect regression, not full Bayesian posterior uncertainty. Known-site offsets estimated on training data only; all unseen-site offsets zero. Training row dependence means fixed penalties are exploratory. Facility ID is used only to look up known-site effect, not as a continuous predictor; new-state IDs do not change prediction. All other models use features only.

OOD: distance to the 20th nearest training observation after median/IQR scaling of three log-continuous predictors separately by reported unit type. IQR floor 1e-6; unsupported type rejected. No target labels enter OOD. Percentile thresholds (50,70,90,95, order statistic via higher quantile) learned from historical calibration feature-only scores. Primary policy knn90. Compare all rows, marginal-range check, four selective policies. Report both retained fraction and conditional RMSE/coverage. The mean fallback on rejected rows is a separate full-coverage point diagnostic, not a verified interval or recommendation. Intervals: historical absolute-residual 90% order statistic pooled; alternative max of pooled and qualifying site-specific radii (minimum 100 calibration rows per site). Neither guarantees coverage under state/site shift or serial dependence. Lower bounds clipped at zero, upper bounds unrestricted. Historical P90 high-tail diagnostic is NOT a regulatory threshold.

## New-state results (row weighted)

| Model | All RMSE | MAE | 90% interval coverage | Mean width | RMSE on knn90 accepted |
|---|---:|---:|---:|---:|---:|
| Mean | 0.024133 | 0.019325 | 98.75% | 0.075000 | 0.019345 |
| Raw HGB | 0.032264 | 0.019107 | 74.60% | 0.046073 | 0.007337 |
| Bounded HGB | 0.025524 | 0.014052 | 86.59% | 0.053046 | 0.007378 |
| Bounded ridge | 0.024284 | 0.015625 | 99.01% | 0.076029 | 0.007780 |
| Partially pooled ridge | 0.019408 | 0.010478 | 98.80% | 0.065851 | 0.007513 |

RMSE, MAE and width in lb/MMBtu. Partial pooling improves all-row RMSE 19.6% and MAE 45.8% over mean and reduces average interval width 12.2% at similar, conservative aggregate coverage. Equal-facility mean site RMSE is 0.018470 versus mean baseline 0.024746 (25.4% lower), whereas raw boosting's 0.022115 is also lower than the equal-site mean, demonstrating size weighting effects. Partial-pool RMSE improves mean in both states (ME 0.020578 vs 0.024865, NH 0.016953 vs 0.022670). The same method **fails** the reused Delaware leave-facility-out task (0.061844 vs mean 0.040027), so it is not a generally reliable transfer policy and has not become a deployment selection. Raw HGB remains better on Delaware temporal (0.028483 vs partial pool 0.041789).

The empirical cap eliminated catastrophic positive-link extrapolation in this benchmark: zero breaches across 471,030 bounded interval-prediction rows, maximum 0.508748 lb/MMBtu. This does not imply true outcomes cannot exceed the cap, or that bounds alone improve accuracy.

## Selective risk and monitoring failure

At knn90 the retained set is identical for each model: 12,667/42,457 (29.83%). Comparison within that SAME subset is valid; comparison to all-row error alone is not. Partial pooling has RMSE 0.007513 vs mean 0.019345 on accepted observations. But 29,790 are rejected (70.17%), and one New Hampshire facility has zero retained rows (9,823 rows). Even less strict knn95 retains 46.26%; marginal range retains 82.32%, but partial-pool RMSE worsens on that subset to 0.020103. Raw HGB incurs severe shift on all rows yet performs well selectively; no OOD guarantee. Partial-pool mean fallback on rejected rows has all-row RMSE 0.022082 vs 0.019408 without abstention; rejection plus fallback is not the best all-row point policy here.

**Critical high-tail failure:** 541 new-state observations exceed or equal the training P90. Partial pooling's pooled nominal-90% interval has upper bound below P90 for 344 of those observations (63.59% false reassurance among historical-high labels). On the knn90 retained set, 28 high-tail observations occur, and all 28 are falsely reassured even though overall interval coverage is 99.61%. Worst-calibration-site radius increases aggregate width and improves coverage modestly, but still gives 297/541 false reassurances for partial pooling. Aggregate coverage is dominated by low emissions. The mean baseline has no false reassurance here but that alone does not establish useful alarms. These are diagnostic results, not a safe emissions monitor; no regulatory or safety claims.

## Evidence and reproduction
Local 8 new unit tests passed (including extreme inputs and unknown-site zero offsets), all 6 older external tests also passed. Audit refits all models from source, recomputes 785,050 test interval rows and 79,890 calibration rows, every OOD distance/policy mask, point-cap consistency, interval radius/bound, metrics, and confirms site/year disjointness. 424,570 test interval records concern new states (42,457 × 5 models × 2 interval strategies); 7 folds, 70 model/interval slots, 1,620 metric rows. No new-state labels in fitting or calibration. The [compact evidence](../results/evidence-v0.4) retains aggregate, state, facility primary, equal-site and fallback metrics; full predictions, calibration, all policy groups, filter counts and receipts are generated and uploaded in CI.

```sh
python -m pip install -r requirements.txt scipy==1.17.0
python acquire_external.py
python acquire_transfer.py
python -m pytest -q tests/test_transfer.py tests/test_external_benchmark.py
python transfer.py
python audit_transfer.py
python verify_v04_replay.py
```

Future study: design an explicit tail-risk/abstention acceptance gate using historical facilities only, keeping a further independent state holdout. Treat sample selection and worst-facility performance as constraints, not only pooled RMSE. Seek operating/fuel/reference-condition metadata to justify true physically derived bounds; do not re-tune v0.4 using the two newly exposed states and call them untouched.

### Hosted numerical replay qualification
The first hosted v0.4 run ([50627463910](https://github.com/Open-Energy-Methods/TurbineEmissionsBench/actions/runs/50627463910)) passed source checks, tests, simulation and complete refit/audit, but strict local-table comparison failed for bounded HGB on reused Delaware leave-facility-out diagnostics: first reported RMSE 0.0475504394 vs local 0.0475469436 lb/MMBtu. The frozen model/protocol, original local evidence and holdout evaluation remain unchanged. After this discrepancy, the replay verifier was amended to record every non-strict table/column difference and permit narrowly scoped absolute tolerances only for that reused diagnostic model (rate metrics ≤0.0005 lb/MMBtu, coverage ≤0.005, interval-score/max-prediction ≤0.002, false-reassurance count difference ≤max(1, ceil(0.01 × high-tail n))). All new-state results, data identities, split counts, other models and OOD retention remain under the original strict comparison (rtol 1e−8, atol 1e−10). The workflow uploads full outputs even if replay fails, to permit independent inspection. No result or model was retuned to match the hosted runner.

The [second hosted run](https://github.com/Open-Energy-Methods/TurbineEmissionsBench/actions/runs/50627953174) also passed the full refit audit and tests, but failed the secondary interval-score tolerance (maximum 0.003533 lb/MMBtu difference for a reused Delaware facility diagnostic vs 0.002 tolerance). The tolerance was **not widened again**. The [complete hosted artifact](https://github.com/Open-Energy-Methods/TurbineEmissionsBench/actions/runs/50627953174/artifacts/17366507951) was downloaded and SHA-256 verified. Independent local comparison of every saved row found all 424,570 new-state interval predictions and 13,315 associated calibration predictions equal at strict numeric tolerance; all source keys, OOD decisions and discrete columns match across all 785,050 test and 79,890 calibration rows. All non-diagnostic full metrics matched at strict tolerance. Non-strict prediction differences occurred only in reused Delaware bounded HGB (21,798 test records, max point difference 0.0008713; 1,191 calibration records, max 0.0031941). Derived intervals also differ there. The [durable verification record](../results/evidence-v0.4/ci_verification.json) includes artifact/member hashes, row-level checks and the failed diagnostic comparison report. Thus primary holdout transfer is verified; the **full cross-platform replay gate remains failed** pending a future deterministic-tree qualification. This does not invalidate the untouched-state results, nor establish generalizable monitoring performance.
