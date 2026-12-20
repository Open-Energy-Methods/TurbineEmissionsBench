"""Compare regenerated compact evidence, audits and source receipts."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
from study import ROOT
def verify(root=ROOT):
    root=Path(root);a=root/'results/v0.4-transfer';b=root/'results/evidence-v0.4';m=pd.read_csv(a/'metrics.csv')
    for f in ('all_state_metrics.csv','facility_primary_metrics.csv','folds.csv','site_effects.csv','site_radii.csv','site_macro_metrics.csv','filter_counts.csv','unit_coverage.csv','fallback_metrics.csv'):
        if f=='all_state_metrics.csv':z=m[m.group.isin(['all','state'])].reset_index(drop=True)
        elif f=='facility_primary_metrics.csv':z=m[(m.group=='facility')&(m.policy.isin(['all','knn90']))].reset_index(drop=True)
        else:z=pd.read_csv(a/f)
        pd.testing.assert_frame_equal(z,pd.read_csv(b/f),check_dtype=False,rtol=1e-8,atol=1e-10)
        print(f'PASS {f}: {len(z)} rows')
    c=json.loads((a/'audit.json').read_text());d=json.loads((b/'audit.json').read_text())
    for k in d:
        if k=='max_bounded_prediction':assert np.isclose(c[k],d[k],rtol=1e-10,atol=1e-12)
        else:assert c[k]==d[k],k
    assert json.loads((a/'source_receipt.json').read_text())==json.loads((b/'source_receipt.json').read_text())
    print('PASS audit and source receipts')
if __name__=='__main__':verify()
