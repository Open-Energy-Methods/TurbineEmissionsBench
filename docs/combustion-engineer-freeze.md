# Combustion Engineer application portfolio — 2026-12-22

This is a research-portfolio snapshot, not an industrial qualification, production release, regulatory tool, or a claim that the work was performed for an employer. AI-assisted implementation and verification are acknowledged in both repository READMEs. The freeze closes feature development for the application; remaining scientific questions belong to a future research cycle, not an application prerequisite.

## Start here (review in ~10 minutes)

1. [CombustionBench, frozen D20b revision](https://github.com/Open-Energy-Methods/CombustionBench/tree/0dac7fe1164f33e966707d2f17751d9d61eb18c2) — detailed combustion chemistry, 1D flames, extinction screening, PSR/PFR, dilution/quench, reaction-path budgets and mechanism sensitivity.
2. [D20b exact-source reconstruction results](https://github.com/Open-Energy-Methods/CombustionBench/blob/0dac7fe1164f33e966707d2f17751d9d61eb18c2/results/evidence-v0.4d20b/README.md) — a focused example of experimentally anchored model diagnosis.
3. [TurbineEmissionsBench physical interface](physical-bridge-v0.9.md), [conditional surrogate](conditional-surrogate-v0.10.md), and [external JSR assessment](external-jsr-v0.11.md) — physically consistent synthetic scenarios, fast approximate chemistry, then a distinct measured-data challenge.
4. [Empirical benchmark limitations](../README.md) — actual field data are separate from synthetic chemistry; the missing-condition gate rejects unjustified coupling.

## Defensible engineering evidence

| Study | Evidence and scope |
|---|---|
| Actual residence time | At 20 bar, the prior nominal 2 ms definition gives 0.709–0.820 ms actual inventory time; matched-actual-time comparisons change interpretation. [Audit](https://github.com/Open-Energy-Methods/CombustionBench/blob/0dac7fe1164f33e966707d2f17751d9d61eb18c2/docs/residence-audit-v0.2.md). |
| Premixed flame speed | 56 matched methane-air measurements, 47 distinct conditions; unmodified GRI MAPE 6.92%, RMSE 2.04 cm/s. Neither NOx nor hydrogen blends validated by this particular study. [Run](https://github.com/Open-Energy-Methods/CombustionBench/actions/runs/50034575824). |
| Quench + pollutant accounting | 324 scenarios with paired adiabatic controls; maximum scaled energy residual 2.14e-5. Concentration separated from pollutant inventory; cooling response not universally monotonic. [Report](https://github.com/Open-Energy-Methods/CombustionBench/blob/0dac7fe1164f33e966707d2f17751d9d61eb18c2/docs/quench-v0.2b.md). |
| Kinetic diagnosis | D20b 10/10 accepted branch-condition slots, 1,140 new flame states independently audited (not independently re-solved); C2/excited module reduces CH3 NRMSE in all five matched conditions. Not rate fitting or universal mechanism ranking. [Run](https://github.com/Open-Energy-Methods/CombustionBench/actions/runs/50558738348). |
| Physics-to-emissions bridge | 324 synthetic cases, 372 stage records and 1,296 historical comparisons; explicit NO2-equivalent mass and both HHV/LHV definitions. Zero of 183,095 previously analyzed field records had adequate matched physics. [v0.9](physical-bridge-v0.9.md). |
| Conditional surrogate | 324 training grid; 72 held-out GRI conditions, median APE 7.18%, P90 8.54%; simple log-rate interpolation had lower absolute RMSE. 176 new direct solver outputs incl. mechanism tests; not an external accuracy measure. [v0.10](conditional-surrogate-v0.10.md). |
| External NOx challenge | 39 published methane/H2 JSR measurements, 390 direct simulations with GRI/CRECK, all numerical gates pass but 0/6 empirical accuracy groups pass. CRECK lower MAE in each series, both overpredict methane NOx; no tuned result or turbine validation. [v0.11](external-jsr-v0.11.md). |

## Suggested CV / interview wording (review before using)

- Developed an AI-assisted, reproducible Cantera research benchmark for hydrogen-enriched methane combustion, spanning laminar flames, PSR/PFR residence-time definitions, dilution, quenching, reaction-rate sensitivities and experimental kinetic-model comparisons.
- Investigated NOx formation and reporting through explicit species inventories and fuel-energy accounting; coupled the chemistry benchmark to a conditional emissions surrogate with independently reproduced hosted simulations.
- Distinguished numerical verification from empirical validation, retaining failed comparisons and excluding field observations with insufficient combustion boundary data.

These are independent portfolio studies, not professional combustion-system design experience. Do not describe the surrogate as a field-validated predictor, the idealized extinction limit as blowout, or the preassigned-temperature reactor as a temperature prediction.

## Freeze policy

The named branch `freeze/combustion-engineer-2026-12-22` in CombustionBench points to the immutable D20b evidence commit; the corresponding named branch here points to the final v0.11 evidence and this scope record. Branches are convenience pointers, not GitHub tag/release objects or branch protection. The frozen commit SHAs provide immutable references. No further work or feature creep is needed for the application. Future research could separately pursue exact high-pressure H2/CH4 blended NOx measurements, real boundary and residence distribution matching, additional kinetic mechanisms, and validated engine-scale models; none is silently claimed here.
