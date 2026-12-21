"""Strict independent full-row artifact replay."""
import argparse,json
from pathlib import Path
from itertools import zip_longest
import pandas as pd
COMPACT=('point_metrics.csv','warning_metrics.csv','risk_metrics.csv','gates.csv','risk_bins.csv','reliability.csv','warning_cuts.csv','interval_radii.csv','support_cuts.csv','score_edges.csv','splits.csv','filter_counts.csv')
FULL=('points.csv','warnings.csv','risks.csv','calibration_scores.csv','residual_cal_de_reference.csv','residual_cal_pooled_ridge.csv','residual_cal_facility_tail_ridge.csv')
def compare(reference,regenerated,full=True):
    a,b=Path(reference),Path(regenerated);rows={}
    for file in [*COMPACT,*(FULL if full else [])]:
        n=0
        for x,y in zip_longest(pd.read_csv(a/file,chunksize=40000,dtype={'unit':str,'facility':str},float_precision='round_trip'),pd.read_csv(b/file,chunksize=40000,dtype={'unit':str,'facility':str},float_precision='round_trip')):
            assert x is not None and y is not None
            pd.testing.assert_frame_equal(x,y,check_dtype=False,check_exact=False,rtol=1e-8,atol=1e-10)
            for c in ('scenario','state','facility','unit','date','hour','model','interval','classifier','policy','feature_supported','decision','bin'):
                if c in x:pd.testing.assert_series_equal(x[c],y[c],check_dtype=False,check_exact=True)
            n+=len(x)
        rows[file]=n
    for f in ('manifest.json','source_receipt.json','audit.json'):
        x,y=[json.loads((p/f).read_text()) for p in (a,b)]
        if f=='manifest.json':assert abs(x.pop('rare_factor')-y.pop('rare_factor'))<1e-10
        assert x==y,f
    return dict(status='pass',full_row_level=full,rtol=1e-8,atol=1e-10,rows=rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('reference');p.add_argument('regenerated');p.add_argument('--compact',action='store_true');a=p.parse_args();print(json.dumps(compare(a.reference,a.regenerated,not a.compact),indent=2))
