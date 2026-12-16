# Verified v0.1 baseline

Source commit: `591139b42d4e30684573b18ac0911142586c0b85`. [Successful full CI run](https://github.com/Open-Energy-Methods/TurbineEmissionsBench/actions/runs/49927504182), 14 tests passed. [Full result archive](https://github.com/Open-Energy-Methods/TurbineEmissionsBench/actions/runs/49927504182/artifacts/17059505184), 11 result files and six figures. Source data were fetched from UCI and archive/member hashes verified. The downloaded artifact was inspected and the six pooled test metrics transcribed below. These are source-reported mg/m³ with unresolved reference conditions.

| Target | Model | RMSE | MAE | Bias |
|---|---|---:|---:|---:|
| CO | Mean | 2.225476 | 1.229687 | -0.399304 |
| CO | Ridge | 1.704983 | 1.121385 | -0.784439 |
| CO | Boosting | 1.484129 | 0.890792 | -0.014757 |
| NOx | Mean | 13.758353 | 11.913570 | 8.799202 |
| NOx | Ridge | 9.052690 | 6.930598 | 3.632156 |
| NOx | Boosting | 13.435050 | 11.900868 | 11.284557 |

Python 3.12.16; NumPy 2.3.5; pandas 2.2.3; scikit-learn 1.8.0. Original source archive SHA-256: 55fdb1acc25f05bd9c77aac285c424e9154ffb0dbf1bbadb56b69a1142231295. Test rows 14,542 per pollutant. This is a one-turbine retrospective contemporaneous regression benchmark, not an engine validation or compliance assessment. Artifact availability is subject to retention.
