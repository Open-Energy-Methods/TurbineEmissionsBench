"""Compare the downloaded hosted artifact against locally regenerated v0.4 results.

The primary/new-state and all non-diagnostic records must match at the original
strict numeric tolerance. Deviations in the previously examined Delaware
bounded-HGB diagnostic are reported, not silently accepted as byte-identical.
This does not waive the failed full interval-score qualification.
"""
from pathlib import Path
from itertools import zip_longest
import argparse,json
import pandas as pd
import numpy as np
DTYPE={'facility':str,'unit':str,'fold':str}

def compare(reference,hosted):
    reference,hosted=Path(reference),Path(hosted);details={}
    for file in ('predictions.csv','calibration_predictions.csv'):
        n=new=0;changed={};strict_fail={}
        for a,b in zip_longest(pd.read_csv(reference/file,dtype=DTYPE,chunksize=50000,float_precision='round_trip'),pd.read_csv(hosted/file,dtype=DTYPE,chunksize=50000,float_precision='round_trip')):
            assert a is not None and b is not None and len(a)==len(b) and list(a)==list(b)
            n+=len(a);new+=int((a.scenario=='new_states').sum());diag=(a.scenario=='de_unseen_facility')&(a.model=='bounded_hgb')
            for col in a:
                if pd.api.types.is_float_dtype(a[col]) and pd.api.types.is_float_dtype(b[col]):
                    av=a[col].to_numpy();bv=b[col].to_numpy();delta=np.abs(av-bv);q=~np.isclose(av,bv,rtol=1e-8,atol=1e-10,equal_nan=True)
                    if q.any():
                        t=changed.setdefault(col,{'rows':0,'max_abs_difference':0.,'outside_reused_bounded_hgb':0,'new_state_rows':0})
                        t['rows']+=int(q.sum());t['max_abs_difference']=max(t['max_abs_difference'],float(np.nanmax(delta[q])));t['outside_reused_bounded_hgb']+=int((q&~diag).sum());t['new_state_rows']+=int((q&(a.scenario=='new_states')).sum())
                        if (q&~diag).any():strict_fail[col]=strict_fail.get(col,0)+int((q&~diag).sum())
                else:pd.testing.assert_series_equal(a[col],b[col],check_dtype=False,check_exact=True)
        details[file]=dict(rows=n,new_state_rows=new,strict_differences=changed,non_diagnostic_strict_failures=strict_fail,all_discrete_keys_and_decisions_exact=True)
        assert not strict_fail
        assert not set(changed)&{'actual','ood_score','point_cap','train_mean','train_p90'}
    a=pd.read_csv(reference/'metrics.csv');b=pd.read_csv(hosted/'metrics.csv');new=(a.scenario=='new_states')
    pd.testing.assert_frame_equal(a[new].reset_index(drop=True),b[new].reset_index(drop=True),check_dtype=False,rtol=1e-8,atol=1e-10)
    primary=~((a.scenario=='de_unseen_facility')&(a.model=='bounded_hgb'))
    pd.testing.assert_frame_equal(a[primary].reset_index(drop=True),b[primary].reset_index(drop=True),check_dtype=False,rtol=1e-8,atol=1e-10)
    return dict(row_level_comparison=details,all_new_state_metric_rows_verified=int(new.sum()),primary_strict_replay=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('reference');p.add_argument('hosted');args=p.parse_args()
    print(json.dumps(compare(args.reference,args.hosted),indent=2))
