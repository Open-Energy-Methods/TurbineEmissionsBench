"""Recompute v0.2 metrics and structural chronology from source and saved predictions."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from study import ROOT,YEARS,TARGETS,load_source,score,sha
from shift_recalibration import registry,LEARNERS,EVAL_YEARS

def audit(root=ROOT,output=None):
    root=Path(root);out=Path(output) if output is not None else root/"results/v0.2"
    reg,regsha=registry(root)
    manifest=json.loads((out/"run_manifest.json").read_text())
    if manifest["registry_sha256"]!=regsha or manifest["original_zip_sha256"]!=reg["source_sha256"] or not manifest["evaluation_previously_seen"]:raise ValueError("Manifest identity")
    d=load_source(root/"data/uci551_original.zip",root/"data/source_manifest.json")
    p=pd.read_csv(out/"predictions.csv",float_precision="round_trip");a=pd.read_csv(out/"annual_metrics.csv",float_precision="round_trip");pooled=pd.read_csv(out/"pooled_metrics.csv",float_precision="round_trip")
    key=["year","source_row","target","model","method"]
    if len(p)!=manifest["prediction_rows"] or p.duplicated(key).any() or set(p.year)!=set(EVAL_YEARS) or not np.isfinite(p[["actual","predicted","train_p90"]]).all().all() or p.predicted.min()<0:raise ValueError("Invalid prediction coverage")
    expected=set()
    common={"lagged","lagged_bias","lagged_gated_bias","lagged_affine","expanding","last_year_only"}
    for year in EVAL_YEARS:
        for t in TARGETS:
            for model in LEARNERS:
                methods=common|({"frozen_v01"} if year>=2014 else set())|({"frozen_v01_bias"} if year==2015 else set())
                expected|={(year,t,model,m) for m in methods}
            if year>=2014:expected.add((year,t,"mean","frozen_v01"))
    actual=set(map(tuple,p[["year","target","model","method"]].drop_duplicates().to_numpy()))
    if actual!=expected or len(a)!=len(expected):raise ValueError("Missing or unexpected annual slot")
    def check_metric(s,row):
        for k,v in s.items():
            r=row[k]
            if v is None:
                if not pd.isna(r):raise ValueError("Invalid missing metric "+k)
            elif not np.isclose(v,float(r),rtol=1e-11,atol=1e-12):raise ValueError("Metric mismatch "+k)
    for (year,t,m,method),g in p.groupby(["year","target","model","method"],sort=True):
        g=g.sort_values("source_row")
        source=d[d.year==year].sort_values("source_row")
        np.testing.assert_array_equal(g.source_row,source.source_row)
        np.testing.assert_array_equal(g.actual,source[t])
        if len(g)!=YEARS[year] or g.train_p90.nunique()!=1:raise ValueError("Source coverage")
        tr=d[d.year<=min(2013,year-1)]
        np.testing.assert_allclose(g.train_p90,float(tr[t].quantile(.9)),rtol=0.,atol=1e-12)
        start=year-1 if method=="last_year_only" else 2011
        end=2013 if method.startswith("frozen_v01") else year-2 if method.startswith("lagged") else year-1
        cy=year-1 if method in {"lagged_bias","lagged_gated_bias","lagged_affine","frozen_v01_bias"} else None
        if not (g.train_start_year==start).all() or not (g.train_last_year==end).all() or not (g.train_n==sum(YEARS[y] for y in range(start,end+1))).all() or end>=year:raise ValueError("Temporal training mismatch")
        if cy is None:
            if not g.calibration_year.isna().all():raise ValueError("Unexpected calibration")
        elif cy<=end or cy>=year or not (g.calibration_year==cy).all():raise ValueError("Temporal calibration mismatch")
        rows=a[(a.year==year)&(a.target==t)&(a.model==m)&(a.method==method)]
        if len(rows)!=1:raise ValueError("Annual metric identity")
        check_metric(score(g.actual,g.predicted,g.train_p90.iloc[0]),rows.iloc[0])
    ev=p[p.year>=2014];pooled_count=0
    for (t,m,method),g in ev.groupby(["target","model","method"],sort=True):
        if set(g.year)!={2014,2015}:continue
        row=pooled[(pooled.target==t)&(pooled.model==m)&(pooled.method==method)]
        if len(row)!=1 or len(g)!=14542 or g.train_p90.nunique()!=1:raise ValueError("Pooled identity")
        check_metric(score(g.actual,g.predicted,g.train_p90.iloc[0]),row.iloc[0]);pooled_count+=1
    if len(pooled)!=pooled_count:raise ValueError("Extra pooled metric")
    baseline=pd.read_csv(root/"results/baseline-v0.1/pooled_metrics.csv")
    merged=baseline.merge(pooled[pooled.method=="frozen_v01"],on=["target","model"],suffixes=("_old","_new"),validate="one_to_one")
    if len(merged)!=6:raise ValueError("Baseline coverage")
    max_error=max(float(np.max(abs(merged[k+"_old"]-merged[k+"_new"]))) for k in ("rmse","mae","bias"))
    if max_error>1e-6:raise ValueError("Frozen baseline reconstruction mismatch")
    cal=pd.read_csv(out/"calibration_parameters.csv");assert (cal.calibration_year<cal.year).all() and (cal.calibration_year>cal.train_last_year).all()
    assert (abs(cal.offset)<=cal.reference_scale+1e-12).all() and cal.slope.between(.5,1.5).all()
    assert (cal.gated_trigger==(cal.feature_trigger|cal.bias_trigger)).all()
    drift=pd.read_csv(out/"distribution_shift.csv");assert drift.js_divergence.between(0,1).all() and drift.ks_statistic.between(0,1).all()
    assert len(drift)==3*2*(8+2)
    result=dict(protocol=reg["protocol"],status="pass",source_rows=len(d),prediction_rows=len(p),annual_slots=len(expected),pooled_slots=pooled_count,calibration_records=len(cal),distribution_shift_rows=len(drift),v01_baseline_metrics_max_abs_difference=max_error,source_identity_verified=True,temporal_provenance_verified=True,all_metrics_recomputed=True,evaluation_not_new_holdout=True)
    (out/"audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2));return result
if __name__=="__main__":audit()
