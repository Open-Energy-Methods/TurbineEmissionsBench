# v0.11 — external experimental NOx challenge (laboratory component level)

**Computational verification passes; the predeclared experimental accuracy criterion fails in every group.** This is a published-measurement comparison, not turbine validation. No measurements were simulated as surrogate-training labels, and no reaction constants or boundary values were fitted after viewing the errors.

## Source and predeclared protocol

[Malte et al. (2007), 5th US Combustion Meeting, paper E38](https://faculty.washington.edu/malte/pubs/conferences/Malte%2C%20et%20al%20-%202007paper.pdf), Tables A1 (five CH4), A4 (15 CH4), A6 (19 H2). All 39 pure-fuel measurement rows from the selected tables are retained at the published precision and referenced to 15% O2 on a dry volumetric basis. See the [source screen](v11-source-screen.md), [numeric subset](../data/benchmarks/v11_jsr_measurements.csv), and [hash-pinned protocol](../data/benchmarks/v11_jsr_protocol.json), frozen before computation in commit d733b545f700ef78951892352515864d0c391394.

All experiments are atmospheric. Methane cases are near 1790 K and span two reactor scales/residence regimes; the hydrogen series spans 1279–1791 K and 3.78–5.51 ms. The reported combustion temperature is a recirculation-zone measurement, not necessarily a spatial mean; for H2 the authors report that the peak can be 10–20 K higher. The O2 and uncorrected NOx columns are absent where the source does not report them. A1 preheat is a premixer-stage proxy. The reported pressure (1 atm) is not premixer pressure. This study is held out from the TEB synthetic surrogate but not asserted to be independent of historical mechanism development.

## Model

Prescribe the reported corrected reactor temperature in an energy-off, constant-pressure PSR. Use unmodified Cantera 3.2 GRI-Mech 3.0 and strictly converted author-distributed CRECK159, the same pinned upstream source as v0.10. Fresh premix is CH4 or H2 plus idealized 21% O2/79% N2, at the reported equivalence ratio. Start with TP equilibrium at the reactor temperature, set inlet flow to actual reactor mass divided by reported residence time, and integrate for 100 and 200 residence times. Compare both time horizons; independently check the species balance, elemental conservation, pressure, actual residence and outlet flow. The heat removal implied by the prescribed thermal state is a conditional enthalpy difference, not a measured heat flux or heat-transfer prediction.

For gas mole fractions, NOx dry concentration is 1e6*(X_NO+X_NO2)/(1-X_H2O). Multiply by (20.9-15)/(20.9-O2_dry_percent) for oxygen correction. Independently compare against the pinned CombustionBench pollutant accounting. A1 directly reported dry concentration and oxygen reproduce its source corrected concentration within the frozen rounding tolerance. The experiment sampled conditioned local gas with a chemiluminescent analyzer, not a turbine-exhaust mass rate.

Per case/mechanism, retain the nominal comparison and four separate one-factor sensitivity cases (reactor temperature ±20 K; residence time ±10%). No sensitivity parameter is selected or fitted against measurements. The envelope is descriptive, not a stated measurement uncertainty, confidence interval or calibrated coverage.

## Results (ppmv dry, 15% O2)

| Mechanism | Series | n | MAE | RMSE | Signed bias | Median APE | Within 1 ppm | Descriptive gate |
|---|---|---:|---:|---:|---:|---:|---:|---|
| GRI30 | CH4, 16 cc | 5 | 2.717 | 2.750 | +2.717 | 80.38% | 0/5 | FAIL |
| GRI30 | CH4, 64 cc | 15 | 2.674 | 2.694 | +2.674 | 55.71% | 0/15 | FAIL |
| GRI30 | H2, 64 cc | 19 | 2.019 | 2.710 | +2.019 | 94.74% | 9/19 | FAIL |
| CRECK159 | CH4, 16 cc | 5 | 1.175 | 1.182 | +1.175 | 33.97% | 1/5 | FAIL |
| CRECK159 | CH4, 64 cc | 15 | 2.047 | 2.059 | +2.047 | 43.37% | 0/15 | FAIL |
| CRECK159 | H2, 64 cc | 19 | 1.521 | 2.164 | +1.450 | 47.09% | 10/19 | FAIL |

The deliberately fixed descriptive target was at least 80% of rows in each series within 1 ppm. **0/6** pass. This absolute benchmark is not a regulatory or instrument-accuracy specification. CRECK has lower MAE in all three series, but that is not sufficient to rank mechanisms in different configurations. Both models predict too much NOx in all methane rows. The last H2 case has measured 3.80 ppm, against GRI 8.405 and CRECK 7.676 ppm. Residual dry O2 MAE is 0.285/0.240 percentage points for GRI/CRECK A1 and 0.344/0.392 for A6; no A4 actual oxygen comparison is possible. Only 6/78 nominal measurements fall in the corresponding one-factor sensitivity envelope (GRI 2/39, CRECK 4/39), reinforcing that the tested perturbations alone do not account for the disagreement. These repeated conditions represent three experimental series, not 39 independent devices.

## Verification and interpretation

390 direct simulations; 78 nominal comparisons, all retained. Maximum species balance residual 1.85e-11, elemental residual 3.76e-14, residence relative error 2.23e-16, flow relative error 2.07e-13, horizon NOx difference 3.00e-9 ppm. All frozen numerical gates pass. Independent output audit reconstructs corrected NOx from wet species and reported O2, checks all keys and numerical closure and recomputes comparison metrics. [Evidence directory](../results/evidence-v0.11).

The disagreement can reflect ideal-stirring versus real spatial inhomogeneity, local rather than homogeneous temperature, sampling position, fuel/air simplification, kinetic uncertainty and other missing boundary detail. These are hypotheses, not isolated causal attributions. A converged mass balance cannot validate reaction kinetics. No parameter tuning, mechanism replacement, discarded runs, or post-hoc relaxation of the empirical gate is justified by this result.

All 39 lab measurements remain **not comparable** to the v0.10 turbine-context surrogate as a direct external accuracy evaluation: pressure (1 atm), process topology, residence/dilution/cooling, concentration-versus-energy-normalized basis and (for H2) fuel fractions differ. No H2/CH4 blend external NOx validation or full turbine validation is established. This is the final planned portfolio experiment, not a deployment qualification.

## Reproduce

With pinned CombustionBench checkout at `upstream` and the bridge requirements installed:

```sh
python -m pytest -q -W error tests/test_external_jsr.py
python -W error external_jsr.py --upstream upstream --cache reference
python audit_v11.py
python verify_v11_replay.py results/evidence-v0.11 results/v0.11-jsr
```

[Hosted workflow](https://github.com/Open-Energy-Methods/TurbineEmissionsBench/actions/runs/50933139774); [general regression](https://github.com/Open-Energy-Methods/TurbineEmissionsBench/actions/runs/50933139805), 107 passing tests. Hosted experiment passed all 31 focused tests and completed all 390 direct solves. The downloaded artifact SHA-256 was verified against GitHub; every numeric value and key across all 474 direct/comparison/metric rows was identical to the independent local generation. The hosted evidence also passed the independent output audit. See [CI verification receipt](../results/evidence-v0.11/ci_verification.json).
