"""Strict row-key and numerical comparison of independently generated evidence."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd

def verify(reference,actual):
    a=Path(reference);b=Path(actual)
    result={}
    for name,keys in [('direct.csv',['case_id','mechanism','scenario']),('comparison.csv',['case_id','mechanism']),('metrics.csv',['mechanism','series'])]:
        x=pd.read_csv(a/name,float_precision='round_trip').sort_values(keys).reset_index(drop=True)
        y=pd.read_csv(b/name,float_precision='round_trip').sort_values(keys).reset_index(drop=True)
        assert len(x)==len(y) and list(x.columns)==list(y.columns) and not x.duplicated(keys).any() and not y.duplicated(keys).any()
        delta=0.
        for k in x:
            if pd.api.types.is_numeric_dtype(x[k]) and not pd.api.types.is_bool_dtype(x[k]):
                xv=x[k].to_numpy(dtype=float);yv=y[k].to_numpy(dtype=float)
                assert np.array_equal(np.isnan(xv),np.isnan(yv)),k
                m=np.isfinite(xv);assert np.array_equal(m,np.isfinite(yv)),k
                np.testing.assert_allclose(xv[m],yv[m],rtol=1e-6,atol=1e-7,err_msg=name+': '+k)
                if m.any():delta=max(delta,float(np.max(np.abs(xv[m]-yv[m]))))
            else:pd.testing.assert_series_equal(x[k],y[k],check_dtype=False)
        result[name]={'rows':len(x),'max_absolute_numeric_difference_mixed_units':delta}
    m=json.loads((a/'manifest.json').read_text());n=json.loads((b/'manifest.json').read_text())
    for k in ['source_rows','nominal_comparisons','direct_solves','series_groups','measured_field_rows_comparable_to_v10','descriptive_accuracy_gates_pass','protocol_sha256','source_sha256','basis','scope']:
        assert m[k]==n[k],k
    assert m['mechanism_provenance']['canonical_without_conversion_date_sha256']==n['mechanism_provenance']['canonical_without_conversion_date_sha256']
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('reference');p.add_argument('actual');a=p.parse_args()
    print(json.dumps(verify(a.reference,a.actual),indent=2))
