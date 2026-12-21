# v0.9 — forward chemistry to fuel-normalized NOx bridge

## What is connected

TurbineEmissionsBench now executes the original CombustionBench PSR, PFR, frozen-air mixing and finite-rate parcel cooling routines through a pinned checkout of [CombustionBench commit 0dac7fe](https://github.com/Open-Energy-Methods/CombustionBench/tree/0dac7fe1164f33e966707d2f17751d9d61eb18c2). The six relevant files are SHA-256 verified and byte-identical to their v0.2-B historical counterparts at [f6d9a5c](https://github.com/Open-Energy-Methods/CombustionBench/tree/f6d9a5cbba36877ecc8c967287bbfa474e99d649). No change to the upstream reactor model, rates or original D20b evidence. D20b solves a different question (CH3 reconstruction in burner-stabilized flame profiles); it is not the appropriate source of engine NOx normalization.

The [frozen protocol](../data/benchmarks/v09_physical_bridge_protocol.json) and 324-key [historical reference projection](../data/benchmarks/v09_quench_reference.csv) were committed before new solves. The original source artifact is [quench CI 49933714611, artifact 17060718590](https://github.com/Open-Energy-Methods/CombustionBench/actions/runs/49933714611/artifacts/17060718590). Both original ZIP and CSV member hashes were verified, with reference columns projected without numerical transformation. The historical archived values establish numerical reproduction only.

## Model and energy basis

12 primary states, 36 frozen-mixed states, 108 reacting parcel trajectories, 324 exit states, 372 distinct stage records. Inputs: 700 K dry O2/N2 (21/79 mole), 5 or 20 bar, 0 or 30 vol% H2 in CH4, primary phi 0.45/0.55/0.60, 2 ms actual-inventory PSR, 10 ms PFR, 0/0.25/0.5 kg additional air per kg primary products, wall conductance 0/100/500 kW/(kg K), 1/5/20 ms parcel sample. Same grid as historical source; no new experimental data, no parameter fitting.

At each stage use the PSR's own model mass flow and the known fuel mass fraction of its fresh mixture (independently reconstructed from stoichiometric mole amounts), adding only the declared dilution-air flow. Explicitly interpret the closed parcel as a sampled Lagrangian stage of the modeled stream, not a measured stack. Mole fractions are wet. Total molar flow = 1000 times mass flow / mixture molecular weight (kg/kmol). Each NO and NO2 molar flow is also reconstructed from its independently exported mol/kg-primary inventory. Nitrogen oxides here comprise NO and NO2 only, expressed as NO2 mass equivalent; N2O and other species excluded. No dry ppm/O2-correction is used for the rate.

Fuel LHV and HHV of the declared H2/CH4 blend are independently determined at 298.15 K, 1 atm using complete stoichiometric product enthalpy, with gas-phase H2O for LHV and water condensation for HHV, following [Cantera 3.2 heating-value method](https://cantera.org/3.2/userguide/heating-value.html). The fuel-only mass flow times energy per kg is the denominator (not total gas flow or actual released heat). Model NOx rate = (NO mol/s + NO2 mol/s) × 0.046005 kg/mol × 1.05505585262e9 J/MMBtu / (0.45359237 kg/lb × fuel energy W). Both LHV and HHV columns are explicitly labeled. Conversion constant: international-table Btu, [NIST MBSIR 82-240](https://nvlpubs.nist.gov/nistpubs/Legacy/IR/nbsir81-2401.pdf). NEI reports an NO2-equivalent convention ([EPA explanation](https://www.epa.gov/air-emissions-inventories/how-are-oxides-nitrogen-nox-defined-nei)); this does not establish a matched field-record convention or stack boundary for our filtered CAMPD rows. The [EPA Part 75 guide](https://www.epa.gov/sites/default/files/2015-05/documents/plain_english_guide_to_the_part_75_rule.pdf) describes additional fuel-specific and measurement-basis requirements.

## Local results

All 324 archived keys reproduced four selected historical outputs: 1,296 comparisons passed. Max temperature difference 2.18e-5 K, max absolute NO/NO2/CO differences 3.78e-11 / 9.56e-12 / 1.15e-11 mol/kg original products. All 372 stage rows passed independent flow, species mass, rate, elemental and energy conversion audits. Maximum stage elemental residual 2.30e-14; maximum parcel energy residual 2.13e-5 scaled. Frozen air addition preserved fuel-normalized NO+NO2 rate (max absolute difference 4.17e-17 lb/MMBtu HHV). These are verification results, not measured error estimates.

| Pressure | H2 vol% | Min HHV NOx | Median HHV NOx | Max HHV NOx |
|---|---:|---:|---:|---:|
| 5 bar | 0 | 0.00913 | 0.04054 | 0.18155 |
| 5 bar | 30 | 0.01131 | 0.04932 | 0.23255 |
| 20 bar | 0 | 0.00455 | 0.04439 | 0.33393 |
| 20 bar | 30 | 0.00587 | 0.05736 | 0.43919 |

All rates in lb/MMBtu HHV, 81 correlated designed outputs per group, not statistical populations. Matching phi, pressure, mixing, conductance and elapsed time, H30/CH4 HHV-normalized NOx ratio spans 1.216–1.281 at 5 bar and 1.289–1.323 at 20 bar; all 162 pairs increase on this prescribed GRI grid. LHV rates are 10.96–11.79% higher than HHV equivalents. These are synthetic mechanism sensitivities, **not** predictions of an actual hydrogen retrofit. 20 bar is extrapolative for GRI; no CRECK comparison or industrial validation in this iteration. No plant safety, operations or compliance claim.

## Hosted verification
[Workflow 50926988925](https://github.com/Open-Energy-Methods/TurbineEmissionsBench/actions/runs/50926988925) checked out both repositories at pinned revisions, passed all 16 bridge tests with warnings treated as errors, reran all 324 scenarios, passed all 1,296 historical comparisons, all audit checks and compact replay. The SHA-256-verified downloaded artifact passed independent local re-audit. The default strict full-row replay rejected 70 near-zero enthalpy-change diagnostics exclusively at zero conductance (maximum absolute local-hosted discrepancy 3.8714e-7 J/kg). All other columns passed. The post-run, opt-in `--adiabatic-roundoff` allowance is 1e-6 J/kg absolute for that one adiabatic diagnostic only (cooled rows and all remaining scientific values retain original tolerance). Full-row replay then passed; this is **a qualified replay**, not an unqualified default strict pass. No model changes, rate changes or relaxation of the frozen historical/conservation gates. [Detailed verification receipt](../results/evidence-v0.9/ci_verification.json).

## Field admissibility

Structurally assess the exact v0.8 benchmark-used schema (verified source counts/manifest) and UCI source manifest; not an audit of every raw field. 146,362 EPA v0.8 evaluation rows and 36,733 UCI source observations have no documented matched exact combustor inlet state, detailed fuel blend, residence times and stack boundary. UCI concentration also has unresolved reference conditions and fuel energy flow. Zero (0) field-matched samples; all 183,095 observations are flagged NOT_COMPARABLE. Vermont has no eligible rows. No synthetic/measured targets joined, no empirical model refitted or new holdout used. The result is a schema-level count, not a row-by-row missingness survey. v0.8's empirical deployment failures remain.

## Reproduce

Clone both repositories independently; checkout CombustionBench at the protocol SHA, then run from TurbineEmissionsBench:

```sh
python -m pip install -r requirements-bridge.txt
COMBUSTIONBENCH_PATH=../CombustionBench python -m pytest -q -W error tests/test_physical_bridge.py
python physical_bridge.py --upstream ../CombustionBench
python audit_v09.py
python verify_v09_replay.py results/evidence-v0.9 results/v0.9-bridge --compact
```

Full scenario, stage and archive replay tables are published by dedicated CI artifact; compact source, readiness, paired comparison, audit and verification evidence are retained in Git. Every field-side status is deliberately non-comparable: no plant rate inferred. The next step is v0.10, a hybrid *conditional scenario* model with uncertainty and independent synthetic verification, followed by matched measured-data acquisition and a frozen external evaluation. Do not treat synthetic similarity as field validation.
