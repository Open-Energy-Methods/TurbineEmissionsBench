"""Compare regenerated v0.3 compact tables and audits with local evidence."""
import json
from pathlib import Path
import pandas as pd
from study import ROOT
def verify(root=ROOT):
    root=Path(root);base=root/'results/evidence-v0.3'
    for family,result,tables in (
        ('uci','v0.3-uncertainty',('annual_metrics.csv','regime_cuts.csv')),
        ('external','v0.3-external',('filter_counts.csv','folds.csv','metrics.csv','site_macro_metrics.csv','unit_coverage.csv'))):
        path=root/'results'/result
        for file in tables:
            a=pd.read_csv(path/('metrics.csv' if family=='uci' and file=='annual_metrics.csv' else file))
            if family=='uci' and file=='annual_metrics.csv':a=a.query("group=='all'").reset_index(drop=True)
            b=pd.read_csv(base/family/file)
            pd.testing.assert_frame_equal(a,b,check_dtype=False,rtol=1e-8,atol=1e-9)
            print(f'PASS {family}/{file}: {len(a)} rows')
        assert json.loads((path/'audit.json').read_text())==json.loads((base/family/'audit.json').read_text())
    a=json.loads((root/'results/v0.3-external/source_receipt.json').read_text());b=json.loads((base/'external/source_receipt.json').read_text());assert a==b
    print('PASS audits and original source SHA-256 receipts')
if __name__=='__main__':verify()
