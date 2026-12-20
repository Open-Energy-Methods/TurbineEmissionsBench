"""Audit source identity, calibration disjointness and every saved interval/metric."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from study import ROOT,load_source,features,support,sha,TARGETS
from uncertainty import (read_protocol,split_history,regime_edges,regimes,YEVAL,LEARNERS,VARIANTS,METHODS,LEVELS,MIN_CAL,summarize)

def audit(root=ROOT,output=None):
    root=Path(root);out=Path(output) if output else root/'results/v0.3-uncertainty'
    registry,rsha=read_protocol(root);m=json.loads((out/'run_manifest.json').read_text())
    if m['protocol_sha256']!=rsha or m['original_zip_sha256']!=registry['source_sha256'] or not m['evaluation_previously_seen']:raise ValueError('Manifest identity')
    d=load_source(root/'data/uci551_original.zip',root/'data/source_manifest.json')
    p=pd.read_csv(out/'predictions.csv',float_precision='round_trip');c=pd.read_csv(out/'calibration_predictions.csv',float_precision='round_trip')
    k=['year','target','model','variant'];pkey=k+['method','nominal','source_row'];ckey=k+['source_row']
    if p.duplicated(pkey).any() or c.duplicated(ckey).any() or len(p)!=m['prediction_n'] or len(c)!=m['calibration_n']:raise ValueError('Row identity')
    expected={(y,t,l,v) for y in YEVAL for t in TARGETS for l in LEARNERS for v in VARIANTS}
    if set(map(tuple,p[k].drop_duplicates().to_numpy()))!=expected or set(map(tuple,c[k].drop_duplicates().to_numpy()))!=expected:raise ValueError('Slot coverage')
    source_context={}
    for year in YEVAL:
        base,cfit,cint=split_history(d,year);te=d[d.year==year];Xb=features(base);Xc=features(cint);Xt=features(te);edges=regime_edges(Xb)
        source_context[year]=(cint,te,regimes(Xc,edges),regimes(Xt,edges),support(Xb,Xt).any(axis=1).to_numpy())
    slots=0
    for key,g in p.groupby(k,sort=True):
        year,t,l,v=key;cint,te,cr,tr,flag=source_context[year]
        z=c[(c.year==year)&(c.target==t)&(c.model==l)&(c.variant==v)].sort_values('source_row')
        np.testing.assert_array_equal(z.source_row,cint.source_row);np.testing.assert_array_equal(z.actual,cint[t]);np.testing.assert_array_equal(z.regime,cr)
        if not (z.calibration_year==year-1).all() or not np.isfinite(z.predicted).all() or (z.predicted<0).any():raise ValueError('Calibrator source')
        residual=np.abs(z.actual.to_numpy()-z.predicted.to_numpy())
        expected_p90=float(d.loc[d.year<=min(2013,year-1),t].quantile(.9))
        if set(map(tuple,g[['method','nominal']].drop_duplicates().to_numpy()))!={(a,b) for a in METHODS for b in LEVELS}:raise ValueError('Interval variant coverage')
        baseline=None
        for (method,nominal),h in g.groupby(['method','nominal']):
            h=h.sort_values('source_row');slots+=1
            np.testing.assert_array_equal(h.source_row,te.source_row);np.testing.assert_array_equal(h.actual,te[t]);np.testing.assert_array_equal(h.regime,tr);np.testing.assert_array_equal(h.outside_train,flag)
            if not (h.base_last_year==year-2).all() or not (h.interval_calibration_year==year-1).all():raise ValueError('History metadata')
            if v=='affine':
                if not (h.affine_fit_year==year-1).all():raise ValueError('Affine metadata')
            elif not h.affine_fit_year.isna().all():raise ValueError('Unexpected affine fit')
            np.testing.assert_allclose(h.train_p90,expected_p90,rtol=0,atol=1e-12)
            if not np.isfinite(h[['predicted','lower','upper','radius']]).all().all() or (h.predicted<0).any():raise ValueError('Nonfinite/negative output')
            if baseline is None:baseline=h.predicted.to_numpy()
            else:np.testing.assert_array_equal(h.predicted,baseline)
            for reg in np.unique(tr):
                mask=tr==reg;rr=residual[cr==reg];fb=method=='regime' and len(rr)<MIN_CAL
                if method=='global' or fb:rr=residual
                q=np.sort(rr)[int(np.ceil((len(rr)+1)*nominal))-1]
                np.testing.assert_allclose(h.radius.to_numpy()[mask],q,rtol=0,atol=1e-12)
                if not (h.calibration_n.to_numpy()[mask]==len(rr)).all() or not (h.fallback.to_numpy()[mask]==fb).all():raise ValueError('Radius provenance')
            np.testing.assert_allclose(h.lower,np.maximum(0,h.predicted-h.radius),rtol=1e-13,atol=1e-12)
            np.testing.assert_allclose(h.upper,h.predicted+h.radius,rtol=1e-13,atol=1e-12)
    actual=pd.read_csv(out/'metrics.csv');recomputed=summarize(p)
    pd.testing.assert_frame_equal(actual,recomputed,check_dtype=False,rtol=1e-10,atol=1e-10)
    r=dict(status='pass',source_rows=len(d),prediction_rows=len(p),calibration_rows=len(c),interval_slots=slots,metric_rows=len(actual),source_keys_and_observations_verified=True,calibration_and_prediction_years_verified=True,all_radii_and_bounds_recomputed=True,all_interval_metrics_recomputed=True,independent_holdout=False)
    (out/'audit.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2));return r
if __name__=='__main__':audit()
