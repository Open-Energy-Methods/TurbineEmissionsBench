# v0.7 — hierarchical rare-event transfer, independent point and warning policies

## Frozen evaluation
Protocol commit `1ad3bcd5f53c286148edafd352bdffbb165c0c9e`, model, tests, audit and publisher checksum pin commit `5cecd3fa5926ea4b42982209f86d48ac5c5a1e34` precede opening the selected MA/VT hourly files. Remaining New England states chosen geographically, not representative sampling. Metadata workflow 50892818461, artifact 17477741241 (SHA-256 `0620e4d18de28f6ce99eb5d8b8afed154c5b1598ab568f12da3e900729760953`). [EPA archive record](https://zenodo.org/records/15059567), publisher MD5 plus byte length and independent SHA-256 receipts; MA 110,894,318 bytes, VT 6,162,797 bytes. No substitution if a selected source or eligible sample is absent. [Protocol](../data/benchmarks/v07_rare_event_protocol.json), [publisher pins](../data/benchmarks/v07_source_pins.json).

Use v0.3 eligible reported NOx-rate endpoint (lb/MMBtu), not UCI concentration. The high threshold is fixed DE 2023 Jan–Sep P90, 0.074 lb/MMBtu; **not a legal, operating or regulatory threshold**. Training: DE 2023 Jan–Sep plus previously examined ME/NH/CT/RI 2024 Jan–Mar (51,759 eligible rows, 1,821 high). Risk calibration: April 2024 on prior states (11,462 rows, 222 high). Decision thresholds, feature support, and point interval calibration: May–June prior states (32,305 rows, 259 high). July–December prior-state records are a reused development diagnostic; new MA/VT July–December records form zero-shot facility/state evaluation. None of the selected new-state rows used in feature fitting, scaler, thresholds, training, calibration or model choice. No local site labels or offsets. Model and all calibration objects are built before invoking the new-state reader.

## Model and calibration
Point prediction uses frozen DE reference (partial-pool ridge) and two multi-state polynomial ridge models (four contemporaneous log/load/heat/rate/type predictors, degree 2 including interactions, training standardization, alpha 10). Site weighting inverse facility count, renormalized mean one, then multiply high-label weights by min(20, sqrt(nonhigh/high)), renormalize mean one (actual factor 5.236735). Compare row-weighted ridge to facility-and-tail-weighted ridge. Explicit numerical clipping to [0,1.25 training maximum], not a physical limit. Point RMSE and high-only MAE separate; default row-weighted and facility-level summaries. Not forecasting or causal identification.

Calibrate binary high risk with row and facility-tail weighted degree-two logistic classifiers (C .25, rounded score 1e-8). Raw weighted score is not a probability. Training score deciles define empirical bins; April global bin Beta(1,1) smoothing, type-bin rate shrunk toward global bin using 200 pseudo observations. Site-bin shrinkage recorded only as diagnostic, never applied on new facilities. Report probability Brier and reliability bins separately from raw ranking average precision/AUC. Counts and shrinkage do not account for temporal dependence; no certified confidence. Even within-score-bin calibration under geographic shift can fail.

Feature support from pooled training: within reported unit type, median/IQR standardized three continuous features, 20th nearest neighbor; thresholds at P90 of May–June feature-only score, min 100 type-calibration rows. Point intervals: pooled symmetric 90% empirical residual radius; hierarchical tail guard uses signed 95% residual radii, maximum of pooled high residual 95% order statistic, qualifying type high, and qualifying type/site high residual upper quantile (min 30 high rows). Low bound clipped at zero. No conditional or shift-robust conformal coverage guarantee. Width recorded; wider intervals may simply be uninformative.

Warning rules never use the point interval. Pooled classifier alert cut is largest threshold with at least 95% observed high recall on May–June calibration. Pooled policy on supported rows: alert above cut, low-risk below. Hierarchical rule uses conservative low cutoff = min pooled/type/qualifying type-site (min 30 high) cut; alert at pooled cut; below lower cut low-risk; intermediate or feature-unsupported abstain. Type lacking 30 high calibration rows abstains. Inference uses only type and raw score, not facility labels. This design deliberately separates interval quality and warning performance. "Low-risk" denotes research class, not an assurance of safe operation; a high abstention is neither detection nor false low.

The two classifier alert cuts are 0.05252887 (row) and 0.15117773 (rare weighted); combined-cycle hierarchy does not lower either cut in this calibration. Combustion turbine calibration has only 1 high row, so hierarchical rule abstains for that type. No post-hoc relaxation.

## Already examined prior states
Common 105,637 July–December observations, 833 high. These are descriptive development results, not the untouched test.

| Point model | RMSE (lb/MMBtu) | High-only MAE (lb/MMBtu) |
|---|---:|---:|
| DE reference | .015776 | .118158 |
| Multi-state row ridge | .013465 | .103132 |
| Facility-tail ridge | .022354 | .063484 |

Rare-event weighted ridge cuts high-only MAE by 46.3% but worsens common RMSE by 41.7% relative to DE reference. Pooling alone reduces common RMSE 14.6%. Broad hierarchical guard for tail ridge raises coverage among feature-supported rows from 96.15% to 97.66%, but mean width rises from .05924 to .19342 lb/MMBtu. Point and warning decisions remain separate.

Raw score average precision .111 row vs .498 rare weighted; ROC AUC .926 vs .963. Yet calibrated Brier .00834 row vs .00908 rare weighted; rare-event ranking improvement does not imply better probability calibration. Feature support 88.29%, only 63/833 high rows supported. Hierarchical warning: 45 alerts on those highs, 18 falsely low, 770 high abstentions; 6,107 alerts (precision 0.737%), 82,953 low-risk, 16,577 abstain. Hierarchy reduces alert volume relative to pooled tail through abstention of underqualified combustion-turbine type, not a lower calibrated combined-cycle cutoff. Four research gates passed; supported-high recall and worst-site retention failed. None achieves reliable monitoring.

Six frozen experimental gates retained, with **point feature-supported interval coverage**, not warning-retained coverage, as the independent point gate; empirical thresholds are research design judgments, not standards. Precision and high abstention also reported even though not gates. Serial hourly dependence and facility population differences mean row-level values cannot establish independence or population reliability.

## Untouched Massachusetts/Vermont assessment

MA contributes 69,024 eligible annual observations; 40,725 July–December evaluations, 16 facilities, 808 high observations. VT publisher file exists, 43,920 raw records; **zero passed primary pipeline-natural-gas filtering**, hence no eligible/evaluation records. No alternative state selected. The new-state evaluation is one state, not two; 37,640 combined-cycle (all 808 high), 3,085 combustion turbine (zero high). All new facility keys disjoint from fit/calibration sites.

| Point model | RMSE | MAE among 808 high | Equal-facility mean site RMSE |
|---|---:|---:|---:|
| DE reference | .029779 | .137624 | .035024 |
| Multi-state row ridge | .024487 | .125622 | .029207 |
| Facility-tail ridge | .028196 | .086247 | .029838 |

Units lb/MMBtu. Relative to DE reference, ordinary pooling reduces RMSE 17.77% and high-only MAE 8.72%; tail-weighted reduces RMSE 5.31% and high-only MAE **37.33%**. The pre-specified primary tail-weighted estimator is not the best all-row RMSE, but reduces high error. The hierarchical tail interval's average width .194513 vs .060627 symmetric makes its improved coverage costly; coverage all rows 95.53%, feature-supported coverage 95.34%, high upper miss 7.80%; symmetric high upper miss 73.02%. These empirical metrics do not establish future conditional coverage.

| Classifier | Raw score AP | Raw score AUC | Hierarchical risk Brier | Mean estimated risk |
|---|---:|---:|---:|---:|
| Row | .124011 | .912658 | .017867 | 2.64% |
| Facility-tail | .483429 | .968274 | .016959 | 2.48% |

Observed prevalence 808/40,725 = 1.984%; ranking AP improves 3.90x, calibration Brier improves modestly on MA, but group reliability varies. Calibrated risk is descriptive, not certified probability. Score ranking evaluates all rows, including feature-unsupported, and does not imply actionable warning.

| Warning policy | Alerts | Low-risk | Abstain | High alerts | High false-low | High abstain | Alert precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| Row pooled | 5,862 | 18,736 | 16,127 | 298 | 3 | 507 | 5.08% |
| Tail pooled | 4,434 | 20,164 | 16,127 | 296 | 5 | 507 | 6.68% |
| Primary tail hierarchical | 4,031 | 20,089 | 16,605 | 296 | 5 | 507 | 7.34% |

Primary recall **296/301 = 98.34%** on non-abstained high labels, but 296/808 = 36.63% of all highs alerted; 507/808 = 62.75% high abstained. Five facilities entirely abstained (MA:1599, MA:1660, MA:50002, MA:52026, MA:59882). Hierarchy improves precision by removing unsupported-type decisions, not by lowering combined-cycle cutoff; ordinary row classifier alerts on two more highs, with greater false-alert burden. No claim of robust superiority or monitoring qualification.

| Primary gate | Actual | Result |
|---|---:|---|
| False reassurance among all highs <=5% | 5/808 = 0.62% | pass |
| Nonabstained high alert recall >=95% | 296/301 = 98.34% | pass |
| Low-risk fraction >=20% | 49.33% | pass |
| Nonabstain fraction >=50% | 59.23% | pass |
| Worst facility nonabstention >=20% | 0% | **fail** |
| Point feature-supported interval coverage >=90% | 95.34% | pass |

Result five of six gates, not qualified. Prior-state development fails supported high recall and worst-site retention; only one eligible untouched state; broad intervals; high abstention and low precision strongly limit utility even if five gate metrics pass. Next methodological milestone should measure high-event coverage and alert burden explicitly (not relax OOD or minimum-calibration gate post hoc), diagnose high misses and unsupported facility regimes, and freeze a separate prospective facility/state benchmark before new tuning.

## Verification
Development audit and cross-version reference: all 105,637 common keys and labels exact; baseline max absolute point difference 1.943e-15 lb/MMBtu against v0.6 artifact 17448400015. [Development evidence](../results/evidence-v0.7-development) archived separately before final evaluation. [Baseline check](../results/evidence-v0.7/baseline_verification.json).

[Hosted v0.7 run 50893857337](https://github.com/Open-Energy-Methods/TurbineEmissionsBench/actions/runs/50893857337) and baseline run 50893857370 passed; 44 tests passed. Source artifact 17477878560 and result artifact 17477513550 independently downloaded with published SHA-256 verified. Independent local refit and audit passed; strict replay rtol 1e-8/atol 1e-10 matched every 878,172 point, 439,086 warning, 292,724 risk, 87,534 calibration-score and 96,915 residual-calibration records, all keys and warning decisions exact. [Verification record](../results/evidence-v0.7/ci_verification.json), [compact evidence](../results/evidence-v0.7). Software verification passes, research qualification fails; no regulatory or deployment claim.
