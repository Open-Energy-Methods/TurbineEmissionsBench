"""Verify same evaluation keys, labels and global predictions against v0.5 artifact."""
import argparse,json
from pathlib import Path
import pandas as pd
import numpy as np
def compare(v05,v06):
    ks=['state','facility','unit','date','hour'];dtype={'unit':str,'facility':str}
    a=pd.read_csv(Path(v06)/'points.csv',dtype=dtype,float_precision='round_trip')
    a=a[a.budget==0]
    chunks=[]
    for q in pd.read_csv(Path(v05)/'predictions.csv',chunksize=100000,dtype=dtype,usecols=ks+['actual','predicted','scenario','model','interval'],float_precision='round_trip'):
        chunks.append(q[q.scenario.isin(['reused_me_nh','new_ct_ri'])&q.model.eq('partial_pool_ridge')&q.interval.eq('symmetric90')&(q.date>='2024-07-01')])
    b=pd.concat(chunks,ignore_index=True);j=a.merge(b,on=ks,validate='one_to_one',suffixes=('_v06','_v05'))
    assert len(j)==len(a)==len(b)
    assert np.array_equal(j.actual_v06,j.actual_v05)
    assert np.allclose(j.predicted_v06,j.predicted_v05,rtol=1e-8,atol=1e-10)
    return dict(status='pass',rows=len(j),source_keys_exact=True,labels_exact=True,global_prediction_rtol=1e-8,global_prediction_atol=1e-10,max_prediction_delta=float(abs(j.predicted_v06-j.predicted_v05).max()))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('v05');p.add_argument('v06');a=p.parse_args();print(json.dumps(compare(a.v05,a.v06),indent=2))
