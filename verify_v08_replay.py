"""Compare v0.8 compact reports or full-row decision replay with strict tolerances."""
import argparse,json
from pathlib import Path
from itertools import zip_longest
import pandas as pd
COMPACT=('metrics.csv','gates.csv','diagnostics.csv','reasons.csv','high_support_cuts.csv','feature_envelopes.csv')
def compare(reference,regenerated,full=True):
    a,b=Path(reference),Path(regenerated);rows={}
    for file in [*COMPACT,*(['decisions.csv'] if full else [])]:
        n=0
        for x,y in zip_longest(*[pd.read_csv(p/file,chunksize=40000,dtype={'unit':str,'facility':str,'value':str},float_precision='round_trip') for p in (a,b)]):
            assert x is not None and y is not None
            pd.testing.assert_frame_equal(x,y,check_dtype=False,check_exact=False,rtol=1e-8,atol=1e-10)
            for c in x.columns:
                if x[c].dtype.kind in ('O','U','S','b','i','u'):pd.testing.assert_series_equal(x[c],y[c],check_dtype=False,check_exact=True)
            n+=len(x)
        rows[file]=n
    for f in ('manifest.json','audit.json'):assert json.loads((a/f).read_text())==json.loads((b/f).read_text()),f
    return dict(status='pass',full_row_level=full,rtol=1e-8,atol=1e-10,rows=rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('reference');p.add_argument('regenerated');p.add_argument('--compact',action='store_true');a=p.parse_args();print(json.dumps(compare(a.reference,a.regenerated,not a.compact),indent=2))
