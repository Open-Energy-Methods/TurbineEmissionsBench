"""Independently verify external filtering, split keys, interval radii and scores."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from study import ROOT
from external_benchmark import load_external,split,VARIANTS,xfeatures,summarize

def audit(root=ROOT,output=None):
    root=Path(root);out=Path(output) if output else root/'results/v0.3-external';d,counts=load_external(root)
    pd.testing.assert_frame_equal(pd.read_csv(out/'filter_counts.csv'),counts,check_dtype=False)
    dtype={k:str for k in ('facility','unit','fold')}
    p=pd.read_csv(out/'predictions.csv',dtype=dtype,parse_dates=['date'],float_precision='round_trip')
    c=pd.read_csv(out/'calibration_predictions.csv',dtype=dtype,parse_dates=['date'],float_precision='round_trip')
    key=['scenario','fold','model','variant'];rowkeys=['year','facility','unit','date','hour']
    if p.duplicated(key+rowkeys).any() or c.duplicated(key+rowkeys).any():raise ValueError('Duplicate prediction identity')
    facilities=set(d.loc[d.year==2024,'facility'])
    expected={('temporal','all',l,v) for l,v in VARIANTS}|{('unseen_facility',f,l,v) for f in facilities for l,v in VARIANTS}
    if set(map(tuple,p[key].drop_duplicates().to_numpy()))!=expected or set(map(tuple,c[key].drop_duplicates().to_numpy()))!=expected:raise ValueError('Unexpected folds')
    metadata=pd.read_csv(out/'folds.csv',dtype={'fold':str})
    for k,g in p.groupby(key,sort=True):
        scenario,fold,l,v=k
        tr,ca,te=split(d,scenario,None if scenario=='temporal' else fold)
        if scenario=='unseen_facility' and (fold in set(tr.facility) or fold in set(ca.facility) or set(te.facility)!={fold}):raise ValueError('Facility leakage')
        if tr.date.max()>=ca.date.min() or ca.date.max()>=te.date.min():raise ValueError('Temporal leakage')
        r=metadata[(metadata.scenario==scenario)&(metadata.fold==fold)]
        if len(r)!=1 or tuple(r.iloc[0][['train_n','calibration_n','test_n']])!=(len(tr),len(ca),len(te)):raise ValueError('Fold metadata')
        z=c[(c.scenario==scenario)&(c.fold==fold)&(c.model==l)&(c.variant==v)].sort_values(rowkeys)
        g=g.sort_values(rowkeys);te=te.sort_values(rowkeys);ca=ca.sort_values(rowkeys)
        for actual,source in ((g,te),(z,ca)):
            pd.testing.assert_frame_equal(actual[rowkeys+['unit_type','actual']].reset_index(drop=True),source[rowkeys+['unit_type','actual']].reset_index(drop=True),check_dtype=False)
            if not np.isfinite(actual.predicted).all() or (actual.predicted<0).any():raise ValueError('Prediction support')
        Xt=xfeatures(te);Xtr=xfeatures(tr)
        np.testing.assert_array_equal(g.outside_train,(Xt.lt(Xtr.min())|Xt.gt(Xtr.max())).any(axis=1))
        err=np.sort(abs(z.actual-z.predicted));q=err[int(np.ceil((len(err)+1)*.9))-1]
        np.testing.assert_allclose(g.radius,q,rtol=0,atol=1e-12)
        np.testing.assert_allclose(g.lower,np.maximum(0,g.predicted-q),rtol=1e-13,atol=1e-12)
        np.testing.assert_allclose(g.upper,g.predicted+q,rtol=1e-13,atol=1e-12)
    summary=summarize(p);pd.testing.assert_frame_equal(pd.read_csv(out/'metrics.csv'),summary,check_dtype=False,rtol=1e-10,atol=1e-10)
    r=dict(status='pass',raw_source_rows=int(counts[counts.stage=='all_source_rows'].n.sum()),eligible_rows=len(d),train_cal_2023_rows=int((d.year==2023).sum()),evaluation_2024_rows=int((d.year==2024).sum()),facilities=len(facilities),evaluation_units=int(d[d.year==2024][['facility','unit']].drop_duplicates().shape[0]),folds=len(metadata),prediction_rows=len(p),calibration_rows=len(c),model_fold_slots=len(expected),metric_rows=len(summary),source_checksums_verified=True,site_and_temporal_split_verified=True,all_metrics_and_radii_recomputed=True,target='reported NOx rate lb/MMBtu; not UCI transfer')
    (out/'audit.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
    # Post-run diagnostic; equal site weighting complements row-weighted scores.
    site=summary[summary.group=='facility']
    macro=site.groupby(['scenario','model','variant'],sort=True).agg(facilities=('group_value','size'),mean_site_rmse=('rmse','mean'),mean_site_coverage=('coverage','mean'),worst_site_coverage=('coverage','min')).reset_index()
    macro.to_csv(out/'site_macro_metrics.csv',index=False)
    return r
if __name__=='__main__':audit()
