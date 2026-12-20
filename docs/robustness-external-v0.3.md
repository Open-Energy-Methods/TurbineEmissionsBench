# v0.3 — external NOx-rate challenge and chronological uncertainty

## Evidence tiers and scope
This release evaluates two **separate** endpoints. It does not claim that a UCI-trained concentration model predicts EPA mass-per-heat-input rates. UCI 551 has no established wet/dry, reference temperature/pressure or oxygen correction and no measured fuel flow. EPA NOx rate (lb/MMBtu) cannot be converted to the UCI concentration basis from these sources alone. No CO transfer result is claimed.

### External-data screening (20 December 2026)

| Candidate and primary source | Assessment |
|---|---|
| UCI 551 ([DOI](https://doi.org/10.24432/C5WC95)) | Reference dataset, not a second turbine. CRAN DLPCA annual copies and GitHub mirrors are duplicates. |
| EPA CAMPD ([EPA data access](https://www.epa.gov/air-emissions-inventories/where-can-i-download-hourly-emissions-data-continuous-monitoring)); EDGI preservation ([2023 DOI](https://doi.org/10.5281/zenodo.15059521), [2024 DOI](https://doi.org/10.5281/zenodo.15059567)) | Accepted as a separate independent reported NOx-rate task. Fixed Delaware files selected before inspection for manageable sizes and consecutive years; not a statistically representative sample. Measured flags required. No CO endpoint or UCI instrument feature mapping. 2024 archive explicitly CC0; raw files are sourced from public EPA-derived records, not committed to Git. |
| De Giorgi et al. ([DOI](https://doi.org/10.17632/2tjc68s5vf.1)) | Laboratory low-NOx combustor, liquid fuel and urea addition, mean/stdev measurements of pollutant concentrations; CC BY 4.0. Useful for independent combustion physics studies; no turbine output/ambient sensor match. Not ingested for v0.3. |
| [ICAO aircraft engine emissions databank](https://www.easa.europa.eu/en/domains/environment/icao-aircraft-engine-emissions-databank) | Engine certification measurements at prescribed landing/takeoff thrust settings. Aircraft engine, fuel-based emission indices, not stationary operational concentration. Separate future task, not validation of UCI. |
| [CoCO2 point source inventory](https://doi.org/10.5281/zenodo.10002124) | Annual facility inventory and derived temporal profiles, not contemporaneous measured turbine features and labels. Excluded for row-level transfer. |

Search is bounded, not exhaustive. For EPA monitoring quality, see the [EPA 2022 emissions data guide](https://www.epa.gov/system/files/documents/2022-07/CAMD%27s%20Power%20Sector%20Emissions%20Data%20Guide%20-%2007182022.pdf). The original registry and acquisition workflow were committed before inspecting the downloaded records (commit f40429b23afd3ae6b46e64a495753f1a80eb0b72; [acquisition run](https://github.com/Open-Energy-Methods/TurbineEmissionsBench/actions/runs/50625193752)). Both Delaware files matched published MD5 and locally verified SHA-256 after downloading the Actions artifact. Acquisition archive SHA-256 4f0d529192c47057118e0c8c56e218dc09cae36a3f41044160c9bfe76a462136. Source receipts are preserved. Schema-specific eligibility rules and model features were implemented following inspection of column names and counts; this is a retrospective implementation, not a prospective preregistration or externally supervised test.

## A. UCI uncertainty under annual shift

Three origin years (2013 development, 2014/2015 reused evaluation), two targets, two v0.1 learners, three point variants (direct regression, capped affine, log1p-transformed regression). Base models learn from all years through Y−2. Source-row ordered preceding year is divided in half: first half fits only affine calibration; second half is held separate for interval calibration for **all** variants. Exact timestamps are absent; no claim about time spacing. Training data alone determine tercile cuts for TEY and ambient temperature; 3×3 groups are operating-regime proxies, not actual load classifications.

Two residual radius approaches: global, or same-regime if the preceding held-back half-year has ≥100 calibration observations, else global fallback. Use order statistic ceil((n+1)c) at nominal coverage c=0.8, 0.9, 0.95. All targets and intervals are nonnegative, upper bound not artificially capped. Chronological shift and time dependence invalidate ordinary exchangeability assumptions; these are conformal-style empirical intervals with **no coverage guarantee**. High-emission tail uses the fixed historical P90, not a legal limit. Report interval score, coverage, width, group-level performance, tail coverage, fraction ambiguous, and historical-high-tail observations with upper bound below threshold (false reassurance), not a safety alert.

At nominal 90%, only 10/48 all-row reused-evaluation year/target/model/variant/method slots reach 90%. Raw HGB results illustrate the tradeoff:

| Target/year | Global coverage | Regime coverage | Global tail coverage | Regime tail coverage |
|---|---:|---:|---:|---:|
| CO 2014 | 86.18% | 89.31% | 48.87% | 72.60% |
| CO 2015 | 93.82% | 79.88% | 73.76% | 81.66% |
| NOx 2014 | 79.09% | 74.95% | 42.97% | 70.31% |
| NOx 2015 | 62.58% | 65.64% | 62.57% | 81.14% |

Regime intervals sometimes protect high observations at the cost of overall coverage and width; they are not a validated cure. For example, 2015 raw HGB NOx regime nominal-90% coverage is just 65.64%. 2014 raw ridge NOx global coverage is 94.79% overall but 25.78% in the historical high-emissions tail; 47.27% of tail observations have upper bound below the threshold. Neither nominal coverage nor aggregate RMSE is adequate on its own.

Audit: 36,733 source observations, 1,561,968 saved interval predictions, 131,628 disjoint calibration predictions, 216 annual method/coverage slots, 1,008 metric rows. Source observations/keys, years, point prediction identity across interval variants, every interval radius/bound and metric recomputed from saved predictions and calibration rows. This tests stored predictions, not an independent implementation of model fitting; hosted replay retrains the models. All six uncertainty unit tests passed locally.

## B. External EPA challenge

Original records 184,008 (2023) and 184,464 (2024). Qualifying observations 17,703 and 18,024. Strict sequential filters: primary fuel exactly Pipeline Natural Gas, reported unit type Combustion turbine or Combined cycle, full operating hour, NOx rate explicitly Measured, heat input explicitly Measured (mixed substitute excluded), no reported associated stacks, finite load and heat >0, finite NOx rate ≥0. Source unit IDs, including `**` prefixes, are preserved. Primary fuel is a reported facility/unit attribute, not proof of actual hourly fuel composition; combined-cycle unit categories do not prove an isolated gas-turbine measurement. No partial-hour arithmetic, no imputation, no inferred unit labels, no pollutant-as-input. Zero reported NOx rates are retained.

Predictors log1p gross load, heat input, heat input/gross load, and reported combined-cycle indicator. Heat input is a denominator of the rate endpoint, so these are contemporaneous monitoring predictors, not independent forecasts. No NOx mass, CO2, unit/facility IDs, or dates as predictors. Ridge and HGB as in v0.1, direct and nonnegative log-rate link log1p(y/0.01); the latter is an empirical positive-output experiment, not mechanistic combustion. Mean benchmark. Training 2023 January–September; calibration October–December; evaluate all eligible 2024 records. Leave-each-facility-out excludes held-out facility from **both** 2023 training and calibration, tests it only in 2024. The temporal baseline uses all 2023 facilities and the same 2024 rows. Five facility folds and one temporal fold; 12 evaluation units. 90% interval global residual order statistic from separate 2023 calibration records.

| Method | Temporal RMSE | Unseen-facility RMSE | Temporal coverage | Unseen-facility coverage |
|---|---:|---:|---:|---:|
| Mean | 0.036314 | 0.040027 | 87.49% | 88.54% |
| Ridge raw | 0.035560 | 0.048539 | 82.61% | 49.40% |
| HGB raw | 0.028483 | 0.049848 | 77.10% | 38.98% |
| HGB positive log | 0.029297 | 0.048342 | 79.89% | 47.13% |
| Ridge positive log | 5.464720 | 83773.914792 | 84.70% | 58.85% |

All RMSE in source lb/MMBtu, row-weighted. Unseen-facility raw HGB 90%-interval coverage drops to 38.98%; the worst site is 0%. Equal-facility macro averaging slightly favors positive-log HGB (mean site RMSE 0.045019 vs mean baseline 0.045903), illustrating weighting sensitivity; facilities vary greatly in row count (30 to 10,899). Mean baseline itself has zero coverage at one tiny facility. These five sites are not a valid generalisation sample for all turbines.

**Unbounded positive-link extrapolation is a failure, not a recommended model.** Ridge log inverse produced >8 million lb/MMBtu in one outside-marginal-support row; raw values are retained rather than silently Winsorised. The nonnegative constraint alone is not physical plausibility. A marginal training-support check also fails as a universal OOD filter: unseen-facility HGB coverage is 30.77% for in-range rows and 84.10% outside; hence in-range does not establish transfer. Future work should test physics-informed bounded or abstaining predictors using independently qualified operating limits, not tune a cap to these failures.

Audit: 180,240 external test predictions, 66,575 calibration predictions, 30 model/fold slots, 100 metric rows, verified filter counts, identities, no facility/temporal leakage, radii/bounds/metrics recomputed. Six external tests passed locally. No UCI-to-EPA direct validation. No operational, regulatory, causal or fleet-wide claims.

## Reproduction
```sh
python -m pip install -r requirements.txt
python download_data.py
python acquire_external.py
python -m pytest -q tests/test_uncertainty.py tests/test_external_benchmark.py
python uncertainty.py
python audit_uncertainty.py
python external_benchmark.py
python audit_external.py
python verify_v03_replay.py
```
[Compact evidence](../results/evidence-v0.3) records annual UCI and external tables. Complete group metrics, calibration rows and test predictions are generated, not committed, and the dedicated GitHub Actions workflow uploads them. CI compares compact tables to the local reference after independent retraining. The separate acquisition workflow uploads the exact public source archives; local acquisition may be blocked by network access, and the program rejects checksum deviations.

### Hosted replay verified

[Baseline CI](https://github.com/Open-Energy-Methods/TurbineEmissionsBench/actions/runs/50626026605) and [v0.3 CI](https://github.com/Open-Energy-Methods/TurbineEmissionsBench/actions/runs/50626026593) both succeeded for study commit `2d00b48d091d6ff720d4f64c02344509d9fae2f5`. The latter retrained models, passed all new tests and both audits, reproduced the compact reference tables, and uploaded the [complete artifact](https://github.com/Open-Energy-Methods/TurbineEmissionsBench/actions/runs/50626026593/artifacts/17366395818). The downloaded ZIP matched the published SHA-256, and all 15 result files were byte-identical to local audited outputs (including every test and calibration record). The [durable verification record](../results/evidence-v0.3/ci_verification.json) includes the artifact and each member hash. The artifact expires 20 March 2027; the source registries and replay pipeline remain in Git.
