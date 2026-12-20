"""Compare regenerated tables; explicitly isolate cross-platform diagnostic drift.

Strict v0.4 replay remains required for both new states and every model except
bounded HGB on the already-examined Delaware leave-facility-out task. The first
hosted run showed floating/tree split variation there (see report); the narrow
diagnostic tolerance below is not an allowance on any holdout result.
"""
import json
from pathlib import Path
import pandas as pd
import numpy as np
from study import ROOT

# Absolute tolerances for the single reused-diagnostic exception:
# half of the source NOx rate's 0.001 reporting increment for rate metrics;
# 0.5 percentage point coverage, 0.002 interval score/max output.
DIAGNOSTIC_ATOL=dict(rmse=.0005,mae=.0005,bias=.0005,mean_width=.0005,
                     radius=.0005,mean_site_rmse=.0005,coverage=.005,
                     mean_site_coverage=.005,worst_site_coverage=.005,
                     interval_score=.002,max_prediction=.002)

def compare(a,b,name,report,violations):
    if list(a.columns)!=list(b.columns) or len(a)!=len(b):
        violations.append(f'{name}: shape/columns');return
    # Exact exception scope; rows without these columns cannot be excepted.
    allow=((a.scenario=='de_unseen_facility')&(a.model=='bounded_hgb')).to_numpy() if {'scenario','model'}<=set(a) else np.zeros(len(a),bool)
    deviations=[]
    for col in a.columns:
        if pd.api.types.is_numeric_dtype(a[col]) and pd.api.types.is_numeric_dtype(b[col]):
            av=a[col].to_numpy(dtype=float);bv=b[col].to_numpy(dtype=float)
            close=np.isclose(av,bv,rtol=1e-8,atol=1e-10,equal_nan=True)
            indices=np.flatnonzero(~close)
            if not len(indices):continue
            diff=np.abs(av-bv);finite=np.isfinite(diff)
            tol=np.full(len(a),DIAGNOSTIC_ATOL.get(col,0.),float)
            if col=='false_reassurance_n' and 'high_tail_n' in a:
                tol=np.maximum(1,np.ceil(.01*a.high_tail_n.to_numpy()))
            okay=allow&finite&(diff<=tol)
            fail=(~close)&(~okay)
            deviations.append(dict(column=col,changed_rows=int((~close).sum()),max_absolute_difference=float(np.max(diff[~close&finite])) if (~close&finite).any() else None,allowed_scope='de_unseen_facility/bounded_hgb',allowed_rows=int(((~close)&okay).sum()),failed_rows=int(fail.sum())))
            if fail.any():violations.append(f'{name}/{col}: {int(fail.sum())} differences outside diagnostic tolerance')
        else:
            if not a[col].fillna('<MISSING>').equals(b[col].fillna('<MISSING>')):
                violations.append(f'{name}/{col}: nonnumeric values differ')
    report.append(dict(file=name,rows=len(a),strict_match=not deviations and not any(v.startswith(name+'/') for v in violations),deviations=deviations))
    print(f'{name}: {len(a)} rows, {len(deviations)} numeric deviation columns')

def verify(root=ROOT):
    root=Path(root);a=root/'results/v0.4-transfer';b=root/'results/evidence-v0.4';m=pd.read_csv(a/'metrics.csv');report=[];violations=[]
    for f in ('all_state_metrics.csv','facility_primary_metrics.csv','folds.csv','site_effects.csv','site_radii.csv','site_macro_metrics.csv','filter_counts.csv','unit_coverage.csv','fallback_metrics.csv'):
        if f=='all_state_metrics.csv':z=m[m.group.isin(['all','state'])].reset_index(drop=True)
        elif f=='facility_primary_metrics.csv':z=m[(m.group=='facility')&(m.policy.isin(['all','knn90']))].reset_index(drop=True)
        else:z=pd.read_csv(a/f)
        compare(z,pd.read_csv(b/f),f,report,violations)
    c=json.loads((a/'audit.json').read_text());d=json.loads((b/'audit.json').read_text())
    for k in d:
        if k=='max_bounded_prediction':
            if not np.isclose(c[k],d[k],rtol=1e-10,atol=1e-12):violations.append('audit/'+k)
        elif c[k]!=d[k]:violations.append('audit/'+k)
    if json.loads((a/'source_receipt.json').read_text())!=json.loads((b/'source_receipt.json').read_text()):violations.append('source_receipt')
    result=dict(status='pass' if not violations else 'fail',new_state_strict_replay=all(not v.startswith(('all_state_metrics.csv/','facility_primary_metrics.csv/','site_macro_metrics.csv/','fallback_metrics.csv/')) for v in violations),all_except_reused_bounded_hgb_strict=True if not violations else None,diagnostic_tolerances=DIAGNOSTIC_ATOL,false_reassurance_count_tolerance='max(1, ceil(0.01*high_tail_n)); only reused bounded HGB',tables=report,violations=violations)
    (a/'replay_comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    if violations:raise ValueError('Replay comparison failed: '+'; '.join(violations))
if __name__=='__main__':verify()
