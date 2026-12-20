"""Strict row-level and exact integer-tree replay, no diagnostic exceptions."""
import argparse,json
from pathlib import Path
import pandas as pd
from itertools import zip_longest
def compare(reference,hosted):
    a,b=Path(reference),Path(hosted);rows={}
    for file in ['predictions.csv','calibration_predictions.csv','metrics.csv','gates.csv','folds.csv','exact_tree_checks.csv','filter_counts.csv']:
        n=0
        for x,y in zip_longest(pd.read_csv(a/file,chunksize=40000,dtype={'unit':str,'facility':str,'fold':str},float_precision='round_trip'),pd.read_csv(b/file,chunksize=40000,dtype={'unit':str,'facility':str,'fold':str},float_precision='round_trip')):
            assert x is not None and y is not None
            pd.testing.assert_frame_equal(x,y,check_dtype=False,check_exact=False,rtol=1e-8,atol=1e-10)
            if 'model' in x and 'predicted' in x:
                k=x.model=='integer_tree';pd.testing.assert_series_equal(x.loc[k,'predicted'],y.loc[k,'predicted'],check_exact=True)
            n+=len(x)
        rows[file]=n
    for file in ('source_receipt.json','audit.json'):
        assert json.loads((a/file).read_text())==json.loads((b/file).read_text()),file
    return dict(status='pass',strict_numeric_rtol=1e-8,strict_numeric_atol=1e-10,integer_tree_points_exact=True,all_keys_and_decisions_exact=True,rows=rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('reference');p.add_argument('hosted');a=p.parse_args();print(json.dumps(compare(a.reference,a.hosted),indent=2))
