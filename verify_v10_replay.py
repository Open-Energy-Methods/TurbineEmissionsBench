"""Numerical comparison: exact discrete decisions, scientific values and separate residual gates."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
FILES=('direct','direct_primaries','predictions','metrics','calibration_scores','group_metrics','mechanism_test','sensitivity_grid','sensitivity_summary','sensitivity_oat','ood_checks','gates')
COMPACT=('metrics','calibration_scores','group_metrics','mechanism_test','sensitivity_summary','sensitivity_oat','ood_checks','gates')
def compare(reference,regenerated,compact=False):
    a,b=Path(reference),Path(regenerated);rows={};deltas={}
    for name in (COMPACT if compact else FILES):
        x,y=[pd.read_csv(p/(name+'.csv'),float_precision='round_trip') for p in (a,b)]
        assert list(x.columns)==list(y.columns) and len(x)==len(y),name
        for c in x.columns:
            if x[c].dtype.kind in ('O','U','S','b','i','u') and y[c].dtype.kind in ('O','U','S','b','i','u'):
                pd.testing.assert_series_equal(x[c],y[c],check_dtype=False,check_exact=True)
            else:
                u,v=x[c].to_numpy(dtype=float),y[c].to_numpy(dtype=float)
                assert np.array_equal(np.isnan(u),np.isnan(v)),(name,c)
                # Closure diagnostics individually gated in audit; allow absolute
                # numerical differences near zero; scientific outputs not relaxed.
                atol=1e-7 if 'residual' in c else 1e-9
                np.testing.assert_allclose(u,v,rtol=1e-5,atol=atol,err_msg=f'{name}:{c}')
                d=np.abs(u-v);deltas[name+':'+c]=float(np.nanmax(d)) if np.isfinite(d).any() else None
        rows[name]=len(x)
    for name in ('manifest.json','audit.json','mechanism_provenance.json'):
        x,y=[json.loads((p/name).read_text()) for p in (a,b)]
        if name=='manifest.json':
            np.testing.assert_allclose(x.pop('calibration_log_radius'),y.pop('calibration_log_radius'),rtol=1e-5,atol=1e-9)
        if name=='audit.json':
            for k in ('max_parcel_energy_scaled','max_primary_residual'):np.testing.assert_allclose(x.pop(k),y.pop(k),rtol=1e-5,atol=1e-7)
        if name=='mechanism_provenance.json':
            # ck2yaml includes the conversion timestamp, normalized hash must match exactly.
            x.pop('converted_sha256');y.pop('converted_sha256')
        assert x==y,name
    return dict(status='pass',compact=compact,rtol=1e-5,scientific_atol=1e-9,numerical_diagnostic_atol=1e-7,rows=rows,max_absolute_deltas=deltas)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('reference');a.add_argument('regenerated');a.add_argument('--compact',action='store_true');z=a.parse_args();print(json.dumps(compare(z.reference,z.regenerated,z.compact),indent=2))
