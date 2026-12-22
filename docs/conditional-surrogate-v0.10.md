# v0.10 — conditional physics-informed NOx surrogate

## Scope and pre-registration
A synthetic forward surrogate of pinned CombustionBench, not a measured-engine model. The [frozen protocol](../data/benchmarks/v10_surrogate_protocol.json) and all three datasets were committed before direct off-grid solves (commit 4fc50444266162ade7db64a87ee7ab4c4f5c46c2). Qualification bounds are research design decisions, not industry criteria. Train only on the 324 v0.9 hosted scenario outputs; 12 distinct primary states. Exact archive hashes and projections of source members are pinned. The independently generated off-grid design, seed 20261222, contains 12 calibration and 12 test primary groups, 3 trajectories per group and 2 times per trajectory (72+72). Primary condition groups are disjoint from each other and training. A further 4 deterministic primary groups, 2 trajectories each, 2 times each generate 16 matched GRI/CRECK test points. 160 GRI direct outputs + 16 CRECK outputs = 176; 32 primary states. No measured-data fitting or inverse inference, no changes to upstream mechanisms.

## Models
All take explicitly specified pressure, H2 fuel vol%, equivalence ratio, dilution-air mass ratio, specific conductance and elapsed time. Required fixed context is 700 K fresh/dilution/sink temperatures, 2 ms actual-inventory PSR, 10 ms PFR, dry 21/79 O2/N2, parcel-exit boundary, NO+NO2 on NO2-equivalent HHV rate basis. Unsupported or missing context returns NOT_COMPARABLE; no numerical output. No extrapolation. Three declared models:
- Linear tensor interpolation of the rate.
- Tensor interpolation of log rate, followed by exponentiation.
- Primary physics model: separately interpolate log primary NO+NO2 molar inventory and log exit/primary retention, using log pressure, log time and log1p(UA/100000) axes. Reconstruct rate from the positive molar product inventory and analytic fresh fuel mass fraction/HHV for the stated composition and phi. Same exact energy/mass units as v0.9. This is physics-informed interpolation, not a neural PINN or a new chemical mechanism.

All 972 exact training-grid checks pass. No tuning on calibration or test. Primary model declared in advance. Fuel-only reference heating values from v0.9 checked independently against Cantera and pure-fuel mass averaging.

## Off-grid test
72 held-out GRI outputs; 12 independent primary groups; 6 correlated outputs/group.

| Model | Median APE | P90 APE | MAE lb/MMBtu HHV | RMSE lb/MMBtu HHV |
|---|---:|---:|---:|---:|
| Linear-rate | 33.11% | 68.49% | 0.008411 | 0.009586 |
| Log-rate | 8.22% | 12.76% | 0.001857 | 0.002052 |
| Physics inventory log (primary) | 7.18% | 8.54% | 0.002213 | 0.002816 |

The primary wins on median/P90 relative error and log RMSE, not absolute MAE or RMSE. These trade-offs are retained; no post-test model switching. All three are local synthetic interpolants; 20 bar exceeds the commonly stated GRI pressure range. No operational speed/accuracy claim.

## Uncertainty and model form
Use one maximum absolute log residual per calibration primary group (12 groups); order statistic 11 gives q=0.244255, nominal 80% group-level rank under exchangeability of synthetic groups. The independent random-design test has 72/72 rows and 12/12 groups covered by multiplicative interval [exp(-q),exp(q)] = approximately [0.783,1.277] (upper/lower 1.630). Small designed sample, not field or guaranteed future calibration.

Alternative mechanism: original verified CombustionBench [v0.3-B artifact 17071325396](https://github.com/Open-Energy-Methods/CombustionBench/actions/runs/49952865498/artifacts/17071325396), projected 144 paired molar-inventory ratios, archived range 0.716–1.345 including GRI ratio 1. Apply only inside comparison rectangular support; no extrapolated mechanism envelope. Acquire exact pinned CRECK author CHEMKIN files, SHA-256 and Git blob checks, strict Cantera 3.2 conversion, 159 species/2459 reactions and 10 finite-rate probes. Exact generated YAML SHA includes timestamp; normalization removes only the conversion date line for replay. New off-grid GRI and CRECK chemistry solves at 16 matched points, independent of training, give ratio range 1.041–1.369. Archived ratio bracket covers 13/16 (three misses); multiplying the primary interpolation interval by archived ratio extrema covers 16/16 CRECK rates. Envelope is a model-form sensitivity scenario, **not a probabilistic mechanism uncertainty interval**. CRECK is not truth, and its mechanism domain is not proven. No conclusion that it is more accurate.

All six frozen synthetic research gates pass (median APE 10%, P90 APE 20%, group coverage ≥75%, interval ratio ≤2.5, mechanism ratio and combined bracket coverage ≥80%). Passing 80% deliberately permits misses; no broader qualification. No field predictions. Direct solver conservation and exact-design audit pass. 12 explicit OOD/missing-input probes return NOT_COMPARABLE.

## Conditional sensitivity to unknown inputs
At 8 bar/15 vol% H2, vary phi, air ratio, UA and time on original grid, holding all fixed context. 81 scenario rates span 0.00810–0.25420 lb/MMBtu HHV, ratio 31.4. At 15 bar/10 vol% H2, 81 span 0.00572–0.32229, ratio 56.4. These are discrete scenario ranges, not bounds on continuous domain, probabilistic estimates or observed engine uncertainty. The one-at-a-time phi variation at specified base produces factors 15.3 and 24.9 respectively. An unknown T or residence time is not covered; no missing state is silently inferred. The earlier v0.9 183,095 field rows remain non-comparable.

## Hosted and independent verification
[Dedicated v0.10 workflow 50931062339](https://github.com/Open-Energy-Methods/TurbineEmissionsBench/actions/runs/50931062339): 24 bridge/surrogate tests, all 176 direct solves, audit and compact replay passed. The downloaded SHA-256-verified artifact passed independent local re-audit and full replay of 623 rows across 12 output CSVs (176 direct and 160 prediction records; other tables include primary states, calibration, diagnostics and sensitivity). Maximum numeric difference 1.39e-17 in the units of the affected value; no replay allowance was relaxed. Both strict CRECK source hashes and conversion-date-normalized YAML hashes match. [Verification receipt](../results/evidence-v0.10/ci_verification.json).

The legacy repository-wide CI initially lacked Cantera and then collected unrelated tests from the nested upstream checkout. Workflow-only corrections add pinned dependencies and scope pytest discovery to the entire TurbineEmissionsBench tests directory. [Full empirical regression](https://github.com/Open-Energy-Methods/TurbineEmissionsBench/actions/runs/50931420679) and [v0.8 regression/replay](https://github.com/Open-Energy-Methods/TurbineEmissionsBench/actions/runs/50931420656) both passed 100 tests; v0.8 also passed the historical simulation and compact replay. Earlier failed runs remain documented, with no change to earlier models.

## Reproduce
From TurbineEmissionsBench, checkout CombustionBench at its pinned 0dac7fe commit, then:
```sh
python -m pip install -r requirements-bridge.txt
COMBUSTIONBENCH_PATH=../CombustionBench python -m pytest -q -W error tests/test_physical_bridge.py tests/test_conditional_surrogate.py
python -W error generate_v10.py --upstream ../CombustionBench --cache reference
python conditional_surrogate.py
python audit_v10.py
python verify_v10_replay.py results/evidence-v0.10 results/v0.10-surrogate --compact
```
Full row-level outputs in dedicated Actions artifact; compact metrics, gates, calibration, sensitivity and model disagreement in [evidence-v0.10](../results/evidence-v0.10). The user-facing surrogate inference API requires explicit fixed context; internal controlled simulation test supplies it intentionally. It must not be used to impute unknown conditions from EPA or UCI load. Next milestone: acquire and pin matched external operating-condition and emissions measurements; separately qualify broader temperature/residence-time and mechanism domains rather than assuming them.
