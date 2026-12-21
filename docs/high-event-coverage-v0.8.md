# v0.8 — high-event coverage and OOD diagnosis

Retrospective study of previously examined v0.7 evaluation rows, using frozen reference decisions and scores. The protocol is fixed in [v08_high_event_coverage_protocol.json](../data/benchmarks/v08_high_event_coverage_protocol.json), committed before running the new calculations. No model refit, new test labels in inference, point-interval modification or new geographic holdout. The inherited CSV scenario name `untouched_new_states` refers to v0.7; Massachusetts is **not untouched in v0.8**. Vermont has zero eligible rows.

## Method
Within unit type, fit a 20-nearest-high-neighbor distance using prior fitting high observations only (threshold 0.074 lb/MMBtu). Scale features by the median and IQR of all fitting rows. Calibrate q90/q95 distances with prior May–June high observations only; at least 20 fitting highs and 30 calibration highs are required. Promote only original abstentions with a frozen score meeting its alert threshold, an eligible unit type and passing high-domain distance. No existing alert/low-risk decision changes. Score-only is a diagnostic upper-bound relaxation, not an eligible deployment policy. Primary q90 fixed before results.

| MA retrospective (40,725 rows, 808 highs) | v0.7 | v0.8 q90 |
|---|---:|---:|
| High alert count | 296 | 757 |
| High low-risk count | 5 | 5 |
| High abstention count | 507 | 46 |
| High retention | 37.25% | 94.31% |
| All-high recall | 36.63% | 93.69% |
| Alert precision | 7.34% | 12.60% |
| Nonabstain fraction | 59.23% | 64.09% |
| False alerts | 3,735 | 5,253 |
| False reassurance among all highs | 0.619% | 0.619% |

461 of 507 high abstentions recovered, alongside 1,518 added false alerts. Five of six original gates pass; three new research thresholds pass. The primary still fails worst-facility coverage (four fully abstained sites, seven below 20%). Among the 46 remaining high abstentions, 31 fail high-domain support and 15 fail the original alert threshold. 340 of 808 high observations are outside at least one historical marginal 1–99% feature envelope; 172 are jointly unsupported despite being within all three marginal envelopes. These overlapping evidence descriptions do not identify a causal mechanism.

Reused ME/NH/CT/RI (105,637 rows, 833 highs): high retention 7.56% → 67.47%, all-high recall 5.40% → 65.31%, precision 0.74% → 3.88%, false alerts 6,062 → 13,475. Primary 5/9 gates pass; four fail. q95 gives MA high recall 94.55%, precision 12.06%; prior recall 74.19%, precision 4.37%. The score-only diagnostic raises recall further but is deliberately ineligible and increases false alerts. No post-test selection of q95.

Combined cycle calibration: 1,507 high fit records and 258 high calibration records; combustion turbine: 314 and **one**, so no type qualification for the latter. No combustion-turbine high evaluation rows in these filtered cohorts. A facility-level failure remains even if overall metrics look strong.

## Reproduction
`python high_event_coverage.py --reference hosted-v07`; `python audit_v08.py --reference hosted-v07`; `python verify_v08_replay.py results/evidence-v0.8 results/v0.8-coverage --compact`. The reference warning, gates, support cuts, manifest and source receipt hashes are pinned by the verified v0.7 evidence; the source CSVs match publisher/source receipts. The hosted workflow reuses exact archived source and reference artifacts, which expire unless retained. If unavailable, restore the pinned bytes from an independently archived copy rather than bypass receipt checks. The compact evidence excludes full decisions, retained in the workflow artifact.

## Verification
[Hosted run 50899090549](https://github.com/Open-Energy-Methods/TurbineEmissionsBench/actions/runs/50899090549) passed all 76 tests, the full simulation, audit and compact replay. The SHA-256-verified downloaded artifact independently matched all 146,362 local decision rows (rtol 1e-8, atol 1e-10; exact keys/decisions) and all six compact CSVs; re-audit passed. Earlier two workflow runs stopped on missing historical regression prerequisites, now corrected. See [CI verification](../results/evidence-v0.8/ci_verification.json).

## Limits and next step
The new thresholds (75% high retention, 70% all-high recall, 10% alert precision; sample-size gate retained) are research design judgments, not accepted operational criteria. Hourly labels are correlated; row counts are not independent events. False alerts and unqualified unit types prevent an operational claim. We do not infer hidden combustor variables or equate measured NOx concentration to fuel-normalized emissions rate. Next: [v0.9 CombustionBench bridge contract](combustionbench-bridge-v0.9.md), an explicit forward scenario / reporting-basis interface, before new independent empirical validation.
