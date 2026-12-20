"""Compare regenerated compact evidence to the committed local reference."""
from pathlib import Path
import json
import pandas as pd
from study import ROOT
TABLES = (
    "annual_metrics.csv", "pooled_metrics.csv", "calibration_parameters.csv",
    "distribution_shift.csv", "paired_row_block_sensitivity.csv",
)

def verify(root=ROOT):
    root=Path(root)
    reference=root/"results/evidence-v0.2"
    actual=root/"results/v0.2"
    for table in TABLES:
        a=pd.read_csv(actual/table)
        b=pd.read_csv(reference/table)
        pd.testing.assert_frame_equal(a,b,check_dtype=False,rtol=1e-8,atol=1e-9)
        print(f"PASS replay {table}: {len(a)} rows")
    a=json.loads((actual/"audit.json").read_text())
    b=json.loads((reference/"audit.json").read_text())
    for k in b:
        if k=="v01_baseline_metrics_max_abs_difference":
            if a[k]>1e-6: raise ValueError(k)
        elif a[k]!=b[k]: raise ValueError(k)
    a=json.loads((actual/"run_manifest.json").read_text())
    b=json.loads((reference/"run_manifest.json").read_text())
    for k in b:
        if k!="python" and a[k]!=b[k]: raise ValueError(k)
    print("PASS replay audit and source/protocol identity")

if __name__=="__main__": verify()
