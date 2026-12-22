# TurbineEmissionsBench

Independent research on measured gas-turbine CO and NOx, physically motivated regression, chronological evaluation and distribution shift. AI-assisted implementation. Companion to [CombustionBench](https://github.com/Open-Energy-Methods/CombustionBench) and [ThermoTwin-F](https://github.com/abhijith-sivaprasadan/thermotwin).

## Data and evidence
[UCI Gas Turbine CO and NOx Emission Data Set](https://archive.ics.uci.edu/dataset/551/gas+turbine+co+and+nox+emission+data+set), DOI [10.24432/C5WC95](https://doi.org/10.24432/C5WC95), CC BY 4.0. 36,733 hourly aggregated observations, one turbine in Turkey, 2011–2015. Train 2011–2013 (22,191); evaluate 2014–2015 (14,542); forward development checks on 2012 and 2013. No fabricated timestamps. Source archive and five member SHA-256 values are checked. The public repository downloads the archive from UCI rather than redistributing the binary.

## Verified baseline results
| Target | Training mean RMSE | Ridge | Histogram boosting |
|---|---:|---:|---:|
| CO | 2.225 | 1.705 | 1.484 |
| NOx | 13.758 | 9.053 | 13.435 |

Units: source-reported mg/m³; reference conditions unresolved. The public reconstruction completed the full CI pipeline, verified the original data archive and passed all 14 tests. The downloaded result artifact reproduces the reported RMSE values to the shown precision. See [verified baseline record](docs/baseline-v0.1.md) and its full CI artifact; binary outputs remain in the artifact rather than the Git tree.

The nonlinear model performed better in forward development checks but deteriorated for NOx in 2014–2015. Measured NOx annual mean fell from 70.008 in 2013 to 60.067 in 2014 and 59.891 in 2015. Pooled NOx bias was +3.632 for ridge and +11.285 for boosting. The causes are not identifiable from this dataset.

## Application portfolio freeze — 2026-12-22
[Combustion Engineer portfolio scope and evidence guide](docs/combustion-engineer-freeze.md). CombustionBench D20b and TEB v0.11 are the bounded research snapshots; no deployment qualification.

## v0.11 — external laboratory NOx challenge
39 published pure CH4/H2 atmospheric jet-stirred reactor measurements; 390 direct simulations and 78 nominal comparisons. All numerical gates pass; **0/6 predeclared experimental accuracy groups pass**. CRECK has lower MAE than GRI in each of the three series, but both consistently overpredict methane NOx. No fitting and no direct external validation of the v0.10 turbine surrogate. Hosted 31 focused tests, independent replay of all 474 table rows (identical numerical values), and 107-test general regression pass. [CI receipt](results/evidence-v0.11/ci_verification.json). [Study](docs/external-jsr-v0.11.md), [frozen protocol](data/benchmarks/v11_jsr_protocol.json), [evidence](results/evidence-v0.11).

## v0.10 — conditional physics-informed NOx surrogate
324 frozen training cases; 144 off-grid calibration/test GRI cases plus 16 matched new GRI/CRECK comparison points (176 direct solver outputs). Primary physics inventory model achieves 7.18% median and 8.54% P90 absolute percentage error on 72 withheld GRI points; ordinary log-rate interpolation has lower absolute RMSE. All six synthetic gates pass; 12/12 test groups covered, historical mechanism bracket 13/16, combined bracket 16/16. Zero field predictions. Hosted 24 tests, full 623-row replay and 100-test repository-wide regression pass. [CI verification](results/evidence-v0.10/ci_verification.json). [Study](docs/conditional-surrogate-v0.10.md), [frozen protocol](data/benchmarks/v10_surrogate_protocol.json), [compact evidence](results/evidence-v0.10).
 
## v0.9 — CombustionBench physics-to-emissions bridge
Pinned upstream PSR/PFR/mixing/cooling solver, 324 synthetic cases and 372 stage records; 1,296 historical temperature/species comparisons pass. Explicit wet molar flow, NO2-equivalent mass, fuel-only energy, separate HHV and LHV rates; zero of 183,095 existing EPA/UCI observations has sufficient matched physical context. Not field validation. Hosted CI (16 tests), simulation and audit passed; independent full-row replay passed with explicit post-run near-zero adiabatic enthalpy diagnostic allowance; default strict replay failure preserved. [CI verification](results/evidence-v0.9/ci_verification.json). [Study](docs/physical-bridge-v0.9.md), [frozen protocol](data/benchmarks/v09_physical_bridge_protocol.json), [compact evidence](results/evidence-v0.9).
 
## v0.8 — high-event coverage and OOD diagnosis (retrospective)
Frozen v0.7 alert-only rescue recovered 461 of 507 high abstentions in Massachusetts; all-high recall 36.63% → 93.69%, high retention 37.25% → 94.31%, precision 7.34% → 12.60%, with 1,518 added false alerts. Eight of nine MA gates pass; five of nine reused-state gates pass. No fresh holdout or operational qualification. Hosted pipeline (76 tests), audit, and strict full-row replay passed across 146,362 decisions. [CI verification](results/evidence-v0.8/ci_verification.json). [Study](docs/high-event-coverage-v0.8.md), [protocol](data/benchmarks/v08_high_event_coverage_protocol.json), [compact evidence](results/evidence-v0.8). Next: [proposed CombustionBench bridge v0.9](docs/combustionbench-bridge-v0.9.md).

## v0.7 — hierarchical rare-event transfer
Frozen zero-shot Massachusetts/Vermont protocol: Massachusetts 40,725 Jul–Dec 2024 observations across 16 facilities; Vermont 0 eligible rows (no replacement). Multi-state pooled ridge improves DE reference RMSE by 17.77%; facility-tail ridge reduces RMSE 5.31% and high-only MAE by 37.33%. Rare-event raw ranking AP .483 vs row .124. Primary hierarchical warning alerts on 296/301 nonabstained highs but abstains on 507/808 highs and five facilities entirely; precision 7.34%, five of six gates pass (worst-site retention fails). Not deployment qualification. Hosted pipeline (44 tests), local audit and strict independent full-row replay passed across 1,794,431 point/warning/risk/calibration records. [Study](docs/hierarchical-rare-event-v0.7.md), [frozen protocol](data/benchmarks/v07_rare_event_protocol.json), [compact evidence](results/evidence-v0.7), [CI verification](results/evidence-v0.7/ci_verification.json).

## v0.6 — chronological measured-site adaptation (retrospective)
For 105,637 common July–December 2024 records across 21 ME/NH/CT/RI facilities, training-only partial-pool global RMSE .015776 lb/MMBtu fell to .013544 after 90 calendar days of site residual-offset adaptation and .013440 with affine correction. Separate April–June calibration uses 43,767 rows. High-tail MAE barely improves. Local symmetric support retains 74.15% but misses all 14 supported high observations; primary tail guard retains only 4.35%, with four failed research gates, one insufficient and one passed. No untouched evaluation, safety, deployment or compliance claim. Hosted verification and strict independent numerical replay passed across 2,535,288 point, warning and support rows. [Study](docs/site-adaptation-v0.6.md), [compact evidence](results/evidence-v0.6), [CI verification](results/evidence-v0.6/ci_verification.json).

## v0.5 — tail-aware warning and deterministic replacement
Frozen CT/RI transfer: 143,666 rows, 16 facilities. Partial-pool RMSE .014942 vs mean .021097; deterministic tree .029644 lb/MMBtu. The tree tail guard alerts on 25/35 supported highs, falsely reassures 10, abstains on 1,017 of 1,052 highs; three of six research gates fail. Full hosted and independent strict-row replay passed all 1,999,539 prediction records and exact integer tree predictions. The historical v0.4 bounded-HGB replay failure remains; new estimator separately qualified. [Study](docs/tail-transfer-v0.5.md), [verification](results/evidence-v0.5/ci_verification.json).

## v0.4 — bounded, partially pooled, selective multi-state transfer
Frozen Delaware-trained models evaluated on 42,457 newly opened 2024 Maine/New Hampshire observations across five facilities and nine reported units. Partial-pool bounded ridge achieved 0.019408 lb/MMBtu all-row RMSE vs mean 0.024133 (19.6% reduction), but failed reused Delaware leave-site-out; no universally reliable model. Empirical point caps had zero violations across 471,030 bounded interval-prediction records, not true physical limits. Type-conditional kNN90 held only 29.83% of new-state rows, rejecting one facility entirely. Even 98.80% all-row coverage hides 344/541 historical-high observations with upper bounds below P90. **Not a deployment or regulatory monitor.** [Protocol and full study](docs/bounded-transfer-v0.4.md), [compact evidence](results/evidence-v0.4), and dedicated CI replay. Hosted refit/source audit passed; all new-state prediction rows matched the local run at strict tolerance. Full cross-platform gate remains failed for a reused Delaware bounded-HGB interval-score diagnostic. See the [verification record](results/evidence-v0.4/ci_verification.json).

## v0.3 — external NOx-rate challenge and predictive uncertainty
The independent EPA CAMPD Delaware 2023–2024 benchmark contains 35,727 eligible full-hour natural-gas-primary turbine/combined-cycle records across five facilities, with 18,024 evaluation rows in 2024. The NOx-rate endpoint (lb/MMBtu) is separate from UCI concentration. Raw boosting improves same-facility temporal RMSE (0.028483 vs mean 0.036314), but performs worse on withheld facilities (0.049848 vs 0.040027) and nominal-90% interval coverage drops to 38.98%. Positive-link ridge is an extreme extrapolation failure. On UCI, only 10/48 nominal-90% evaluated annual slots reach 90% coverage. See [v0.3 protocol, screening and results](docs/robustness-external-v0.3.md), [compact evidence](results/evidence-v0.3) and dedicated Actions replay. Baseline and v0.3 hosted workflows passed, with all 15 downloaded evidence files byte-identical to local audited outputs. No direct UCI-to-EPA transfer or deployment claim.

## v0.2 — distribution shift and annual recalibration
The chronological comparison uses complete prior-year labels, retains all v0.1 features and models, and reuses the previously examined 2014–2015 period. Local and hosted CI audits passed for 637,444 predictions; all eight downloaded result files were byte-identical to local outputs. Pooled NOx RMSE for boosting fell from 13.562 (lagged) to 10.455 (affine), but CO boosting RMSE rose from 1.465 to 1.719. NOx ridge affine achieved 8.647, with a tail-recall tradeoff. The prior-year gate did not discriminate in the evaluation period, and there is no new external holdout. See the [v0.2 protocol and results](docs/shift-recalibration-v0.2.md), [compact evidence](results/evidence-v0.2) and dedicated Actions workflow. To reproduce, run `python shift_recalibration.py`, `python audit_shift_recalibration.py` and `python verify_shift_replay.py` after obtaining the source archive.

## Method
Eight physically motivated contemporaneous predictors: ambient temperature, pressure ratio, humidity, inlet-filter pressure-loss fraction, corrected-flow availability proxy, turbine inlet temperature, turbine temperature-drop fraction, and source TEY. Neither pollutant, year, row number, nor ambiguous CDP/GTEP channels is an input. Fixed ridge and histogram boosting settings. Report RMSE, MAE, signed bias, training-P90 tail precision/recall, support-range checks, paired within-year row-block sensitivity, and exploratory feature ablation and annual associations. The row-block ranges are descriptive, not calibrated confidence intervals.

## Reproduce
```sh
python -m pip install -r requirements.txt
python download_data.py
python study.py
python diagnostics.py
python figures.py
python -m pytest -q
```
For a source archive already downloaded from UCI, place the unmodified ZIP at data/uci551_original.zip. The downloader and benchmark validate it against the recorded hash; no hash mismatch is silently accepted. A changed upstream archive requires provenance review.

## Limitations
One turbine, no exact timestamps, no H2 fraction, no fuel composition or combustor geometry, no established dry/wet or oxygen-reference basis. TEY is a contemporaneous source-reported energy-yield variable, not verified load or power. Corrected-flow availability is a proxy, not measured mass flow. Not forecasting, causal inference, emissions tuning, fleet validation or compliance assessment. The final years were previously used for a separate TEY analysis. Diagnostics reuse the final evaluation and are exploratory. Do not equate UCI total NOx with Cantera NO predictions or calibrate ThermoTwin-F combustion coefficients from these data.
