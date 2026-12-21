"""Cross-platform output replay; exact keys/categories and toleranced scientific values."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
FILES=('primaries','stage_rates','cases','historical_replay','field_readiness','summary','hydrogen_pairs')
COMPACT=('primaries','field_readiness','summary','hydrogen_pairs')
def compare(reference,regenerated,compact=False,adiabatic_roundoff=False):
    a,b=Path(reference),Path(regenerated);rows={};max_delta={}
    for name in (COMPACT if compact else FILES):
        x,y=[pd.read_csv(p/(name+'.csv'),float_precision='round_trip') for p in (a,b)]
        assert list(x.columns)==list(y.columns) and len(x)==len(y),name
        for c in x.columns:
            if x[c].dtype.kind in ('O','U','S','b','i','u') and y[c].dtype.kind in ('O','U','S','b','i','u'):
                pd.testing.assert_series_equal(x[c],y[c],check_dtype=False,check_exact=True)
            else:
                u,v=x[c].to_numpy(dtype=float),y[c].to_numpy(dtype=float)
                assert np.array_equal(np.isnan(u),np.isnan(v)),(name,c)
                # Residuals are independently gated, and near-zero/solver diagnostics
                # may vary with BLAS/architecture: retain deltas rather than demand relative equality to zero.
                atol=1e-7 if 'residual' in c or 'abs_delta' in c else 1e-9
                if c=='exit_T_K_abs_delta':atol=.005 # independent archive temperature gate
                if adiabatic_roundoff and name=='cases' and c=='enthalpy_change_J_per_kg_mixed':
                    ad=x.specific_UA_W_per_kg_K.to_numpy()==0
                    assert np.array_equal(ad,y.specific_UA_W_per_kg_K.to_numpy()==0)
                    np.testing.assert_allclose(u[~ad],v[~ad],rtol=1e-5,atol=atol,err_msg=f'{name}:{c}:cooled')
                    # Adiabatic idealization has zero enthalpy change; this 1 microjoule/kg
                    # absolute comparison is a specific post-run diagnostic allowance.
                    np.testing.assert_allclose(u[ad],v[ad],rtol=0,atol=1e-6,err_msg=f'{name}:{c}:adiabatic roundoff')
                else:
                    np.testing.assert_allclose(u,v,rtol=1e-5,atol=atol,err_msg=f'{name}:{c}')
                d=np.abs(u-v);max_delta[name+':'+c]=float(np.nanmax(d)) if np.isfinite(d).any() else None
        rows[name]=len(x)
    for n in ('manifest.json','audit.json'):
        x,y=[json.loads((p/n).read_text()) for p in (a,b)]
        if n=='audit.json':
            for k in list(x):
                if k.startswith('max_'):x.pop(k);y.pop(k)
        assert x==y,n
    return dict(status='pass',compact=compact,rtol=1e-5,default_atol=1e-9,diagnostic_atol=1e-7,historical_temperature_delta_atol_K=.005,adiabatic_roundoff_allowance_J_kg=1e-6 if adiabatic_roundoff else None,rows=rows,max_absolute_deltas=max_delta)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('reference');a.add_argument('regenerated');a.add_argument('--compact',action='store_true');a.add_argument('--adiabatic-roundoff',action='store_true');z=a.parse_args();print(json.dumps(compare(z.reference,z.regenerated,z.compact,z.adiabatic_roundoff),indent=2))
