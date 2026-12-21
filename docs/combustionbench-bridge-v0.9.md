# CombustionBench → TurbineEmissionsBench v0.9 integration contract

## Status and boundary
The pinned CombustionBench source is [0dac7fe1164f33e966707d2f17751d9d61eb18c2](https://github.com/Open-Energy-Methods/CombustionBench/tree/0dac7fe1164f33e966707d2f17751d9d61eb18c2), specifically [D20b evidence](https://github.com/Open-Energy-Methods/CombustionBench/tree/0dac7fe1164f33e966707d2f17751d9d61eb18c2/results/evidence-v0.4d20b). D20b establishes numerical branch/profile reconstruction evidence for its modeled conditions, not measured commercial turbine NOx rate accuracy. This contract is implemented for a synthetic, controlled-condition forward bridge; see [implementation and evidence](physical-bridge-v0.9.md). It is not a field validation result.

Separate three layers:
1. CombustionBench: audited forward chemistry/transport calculations with fully specified conditions and mechanism.
2. Bridge: explicit physical boundary and units; chemistry scenario library, conversion and admissibility checks.
3. TurbineEmissionsBench: independent measurements, uncertainty, shift detection and retrospective model evaluation. Do not silently fill missing physical inputs.

## Required scenario data
| Field | Requirement |
|---|---|
| scenario_id, source_commit, run/hash, mechanism_id and mechanism SHA-256 | Reproducible provenance; pin Cantera version and solver settings |
| fuel species composition, basis (mole/mass), hydrogen fraction | Explicit, normalized; no inferred H2 blend |
| T_in [K], P_in [Pa], equivalence ratio or air and fuel flows, dilution/humidity if modeled | Operating state, explicit units |
| residence time [s], reactor/stage topology | Model assumption specified and traced; no inference from turbine load |
| outlet species and basis (molar flow or mole fraction plus total molar flow), outlet mass flow [kg/s] | Stage boundary, wet/dry definition; NO and NO2 distinguished |
| fuel mass flow [kg/s], fuel specific energy [J/kg], HHV/LHV basis | Consistent particular fuel and measurement basis; positive input |
| measured NOx reporting convention and fuel energy basis | Must be independently documented and matched before comparing a real-record rate |

Only chemically modeled NO and NO2 can be summed on an explicitly documented reporting basis. If the reported convention is NO2-equivalent, the modeled rate is the sum of NO and NO2 molar flows multiplied by NO2 molar mass. Divide by fuel energy flow to obtain kg/J; conversion to lb/MMBtu uses 0.45359237 kg/lb and 1.05505585262e9 J/MMBtu (IT). Do not use the formula for a different reporting convention. Concentration-only results lack rate information without flow and reference conditions; UCI mg/m³ is a distinct endpoint. State whether modeled NO plus NO2 excludes other nitrogen species. Do not treat final flame composition as stack emissions without explicit modeled boundary/post-combustion process.

## v0.9 milestone
- Implement independent forward scenarios at declared conditions and mechanism hashes, with unit tests on conservation, zero and nonzero species rates, HHV/LHV disagreement, invalid dimensions, missing flow and report conventions.
- Reproduce at least one pinned CombustionBench evidence case where inputs and mole/flow definitions genuinely suffice; if not, extend CombustionBench export explicitly rather than fabricate a field.
- Publish a provenance-rich synthetic chemistry scenario library and machine-readable admissibility flags; CI independently tests conversion and case replay.
- Gate chemistry-to-field matching on measured operating state, fuel composition, energy/reporting basis, flow/boundary and residence time/model specification. Evaluate missingness by source. If inputs are absent, output NOT_COMPARABLE, not a numeric proxy or a predicted measured rate. No mixing of synthetic and observed targets.
- Revisit measured-data validation after additional independent data and a frozen test protocol. A successful interface does not remove v0.8 empirical coverage/precision failures or constitute safety/deployment/compliance qualification.

EPA load, heat input and derived heat rate alone cannot uniquely determine combustor temperature, pressure, residence time, fuel composition or H2 fraction. The first coupling is therefore a forward, controlled-condition benchmark, not an inverse estimate of these hidden quantities. Cross-repository execution and source pins should be versioned separately from measurements.
