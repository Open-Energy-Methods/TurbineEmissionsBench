"""Reproduce compact records, or every output row against a hosted artifact."""
import argparse,json
from pathlib import Path
from itertools import zip_longest
import pandas as pd
from study import ROOT
COMPACT=('point_metrics.csv','warning_metrics.csv','gates.csv','fits.csv')
def compare(reference,regenerated,full=False):
    a,b=Path(reference),Path(regenerated);rows={}
    for file in [*COMPACT,*(['points.csv','warnings.csv','support.csv'] if full else [])]:
        n=0
        for x,y in zip_longest(pd.read_csv(a/file,chunksize=40000,dtype={'unit':str,'facility':str},float_precision='round_trip'),pd.read_csv(b/file,chunksize=40000,dtype={'unit':str,'facility':str},float_precision='round_trip')):
            assert x is not None and y is not None
            pd.testing.assert_frame_equal(x,y,check_dtype=False,check_exact=False,rtol=1e-8,atol=1e-10)
            for c in ('state','facility','unit','date','hour','model','budget','policy','adapted','supported','decision','local_supported','global_supported'):
                if c in x:pd.testing.assert_series_equal(x[c],y[c],check_dtype=False,check_exact=True)
            n+=len(x)
        rows[file]=n
    for f in ('manifest.json','audit.json'):
        assert json.loads((a/f).read_text())==json.loads((b/f).read_text()),f
    return dict(status='pass',full_row_level=full,rtol=1e-8,atol=1e-10,rows=rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('reference',nargs='?',default=ROOT/'results/evidence-v0.6');p.add_argument('regenerated',nargs='?',default=ROOT/'results/v0.6-adaptation');p.add_argument('--full',action='store_true');a=p.parse_args();print(json.dumps(compare(a.reference,a.regenerated,a.full),indent=2))
