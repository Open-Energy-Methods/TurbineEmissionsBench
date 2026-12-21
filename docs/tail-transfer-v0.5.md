# v0.5 — tail-aware transfer and deterministic-tree qualification

## Frozen evaluation
Protocol commit `36adc532160e87003e80e3e339a3ca18c6295884`; model/source pins `897e07888f94a490b58c038689389be34af1f1f1`, before CT/RI source bytes obtained. Publisher metadata from workflow 50685051786, artifact 17389509320. The archived [EPA CAMPD data](https://zenodo.org/records/15059567) were selected by geography, not representative sampling. CT (95,491 eligible hourly records) and RI (48,175) contribute 143,666 records across 16 facilities. Train DE Jan–Sep 2023; all calibration DE Oct–Dec 2023; DE temporal/LOFO and ME/NH are reused diagnostics. No new-state features or labels in model/threshold selection, fit or calibration. Source and endpoint remain the v0.3 screening and NOx lb/MMBtu, not UCI concentration.

## Methods
Deterministic integer tree replaces, but does not retroactively fix, bounded HGB. Quantize load and heat to 0.001 source units, target to 1e-6 lb/MMBtu, and ratio from integer operands. Exact rational split-score comparison with fixed tie order, fixed order-statistic candidates, 40 depth-two boosting rounds, minimum leaf 40, rate 1/5, half-away-from-zero leaf rounding. Per-round point clipping to [0,1.25 training maximum] is an empirical numerical guard, not a physical limit. Reversal of training row order yields identical tree structure and prediction ticks in all eight folds. Compare unchanged mean and partially pooled ridge.

Intervals use historical residual order statistic ceil((n+1)(1-alpha)), no interpolation: symmetric nominal 90%; asymmetric separate nominal 95% signed sides; tail guard raises upper radius to max(asymmetric upper, 95% residual among calibration historical-high labels). High = training P90 (0.074 for full DE), not regulatory. Tail guard also alerts on balanced logistic classifier score exceeding historical calibration 95%-recall cutoff. Classifier scores not calibrated probabilities; no coverage guarantee under shift. Same frozen kNN90 OOD gate; abstain if unsupported. Alert if upper >= P90 or tail classifier triggers; otherwise low-risk research classification, not assurance. Six frozen research gates prevent trivial all-alert/all-abstain policies. No deployment claim.

## Results
| Model | CT/RI RMSE | Symmetric coverage | Tail-guard coverage |
|---|---:|---:|---:|
| Mean | .021097 | 99.30% | 99.46% |
| Partial-pool ridge | .014942 | 99.15% | 79.42% |
| Integer tree | .029644 | 77.05% | 77.00% |

RMSE in lb/MMBtu. Partial pool improves mean by 29.2%, but is not a robust warning policy. Primary tree/tail-guard: 1,052 high records, 1,017 abstained, only 35 supported, 25 alerted, 10 falsely reassured. Supported high recall 71.43%; alert precision 0.1745% (25 / 14,327 alerts); 36,380 low-risk, 92,959 abstained, 50,707 supported. Four facilities completely abstained. The conventional symmetric tree interval gives 20 false reassurances on the same supported high set; asymmetry alone 17; tail guard 10. The low all-high false-reassurance rate (0.95%) is dominated by abstention, not successful detection.

| Gate | Actual | Result |
|---|---:|---|
| False reassurance among all high <=5% | 0.95% | pass |
| Supported high alert recall >=95% | 71.43% | fail |
| Low-risk fraction >=20% | 25.32% | pass |
| Nonabstain fraction >=50% | 35.30% | fail |
| Worst facility nonabstention >=20% | 0% | fail |
| Supported interval coverage >=90% | 96.02% | pass |

Reused DE LOFO tree RMSE .044643, vs earlier bounded HGB .047547 and mean .040027: deterministic replacement helps HGB but remains worse than mean. **All 751 supported high DE LOFO observations falsely reassured**; all six gates failed. Reused ME/NH high recall 27/28, insufficient sample for 30-high gate, precision .81%, retention 29.83%. Statistical independence of serial hourly observations not established.

## Verification
[Hosted workflow](https://github.com/Open-Energy-Methods/TurbineEmissionsBench/actions/runs/50685425368) and baseline workflow 50685425379 passed. SHA-verified result artifact 17389924254, verified against independent local refit using recovered SHA-verified source artifacts. Strict numeric replay rtol 1e-8/atol 1e-10 passed all 1,999,539 prediction records, 55,923 calibration records, 369 metric records, all keys and decisions, and exact integer tree point values. See [verification](../results/evidence-v0.5/ci_verification.json), [gates](../results/evidence-v0.5/gates.csv), [protocol](../data/benchmarks/v05_tail_protocol.json). Historical v0.4 full replay failure remains documented; v0.5 independently qualifies a different estimator, not a claim old HGB was fixed.
