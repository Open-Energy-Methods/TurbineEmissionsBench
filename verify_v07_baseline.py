"""Cross-version exact keys and point baseline comparison on reused H2 2024 rows."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
def compare(v06,v07):
    keys=['state','facility','unit','date','hour'];dtype={'facility':str,'unit':str}
    def subset(path,predicate):
        out=[]
        for q in pd.read_csv(Path(path),chunksize=100000,dtype=dtype,float_precision='round_trip'):
            out.append(q.loc[predicate(q),keys+['actual','predicted']])
        return pd.concat(out,ignore_index=True)
    a=subset(v06,lambda q:q.budget.eq(0))
    b=subset(v07,lambda q:q.scenario.eq('reused_prior_states')&q.model.eq('de_reference')&q.interval.eq('pooled_symmetric90'))
    j=a.merge(b,on=keys,validate='one_to_one',suffixes=('_v06','_v07'))
    assert len(j)==len(a)==len(b) and np.array_equal(j.actual_v06,j.actual_v07)
    assert np.allclose(j.predicted_v06,j.predicted_v07,rtol=1e-8,atol=1e-10)
    return dict(status='pass',rows=len(j),source_keys_exact=True,labels_exact=True,max_abs_prediction_delta=float(abs(j.predicted_v06-j.predicted_v07).max()))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('v06');p.add_argument('v07');a=p.parse_args();print(json.dumps(compare(a.v06,a.v07),indent=2))
