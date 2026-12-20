"""TEB v0.2: annual label-lagged recalibration and descriptive shift diagnostics."""
from pathlib import Path
import json,platform
import numpy as np
import pandas as pd
import sklearn
from study import ROOT,YEARS,FEATURES,TARGETS,MODELS,SEED,load_source,features,model,score,sha,block_indices

PROTOCOL="TEB_v0.2_annual_recalibration_v1"
EVAL_YEARS=(2013,2014,2015)
LEARNERS=("ridge","hist_gradient_boosting")
JSD_TRIGGER=.1
BIAS_TRIGGER=.25
CAP=1.
SLOPES=(.5,1.5)
BLOCKS=(64,128)
DRAWS=200

def registry(root):
    p=Path(root)/"data/benchmarks/v02_shift_protocol.json";r=json.loads(p.read_text())
    expect=dict(protocol=PROTOCOL,development_year=2013,retrospective_evaluation_years=[2014,2015],models=list(LEARNERS),quantile_bins=10,feature_jsd_trigger=JSD_TRIGGER,residual_bias_iqr_trigger=BIAS_TRIGGER,bias_cap_train_iqr=CAP,affine_slope_limits=list(SLOPES),block_rows=list(BLOCKS),block_draws=DRAWS,seed=SEED,evaluation_previously_seen=True)
    if any(r.get(k)!=v for k,v in expect.items()):raise ValueError("Protocol registry mismatch")
    return r,sha(p.read_bytes())

def scale(y):
    y=np.asarray(y,float);iqr=float(np.quantile(y,.75)-np.quantile(y,.25))
    return iqr if iqr>1e-12 else max(abs(float(np.median(y))),1.)

def distributions(ref,cur):
    a,b=np.asarray(ref,float),np.asarray(cur,float)
    if not len(a) or not len(b) or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError("Invalid drift samples")
    if a.min()==a.max():
        t=a[0];ca=np.array([0,len(a),0]);cb=np.array([(b<t).sum(),(b==t).sum(),(b>t).sum()])
    else:
        edges=np.r_[-np.inf,np.unique(np.quantile(a,np.arange(1,10)/10)),np.inf]
        ca=np.histogram(a,edges)[0];cb=np.histogram(b,edges)[0]
    p,q=ca/ca.sum(),cb/cb.sum();m=(p+q)/2
    def kl(x):
        i=x>0
        return float(np.sum(x[i]*np.log2(x[i]/m[i])))
    pooled=np.unique(np.r_[a,b]);ks=float(np.max(abs(np.searchsorted(np.sort(a),pooled,side="right")/len(a)-np.searchsorted(np.sort(b),pooled,side="right")/len(b))))
    return dict(reference_n=len(a),comparison_n=len(b),reference_mean=float(a.mean()),comparison_mean=float(b.mean()),median_shift_over_reference_scale=float((np.median(b)-np.median(a))/scale(a)),js_divergence=.5*(kl(p)+kl(q)),ks_statistic=ks,outside_reference_fraction=float(np.mean((b<a.min())|(b>a.max()))),bins=len(p))

def calibration(ytrain,ycal,pcal):
    yt,y,p=map(lambda x:np.asarray(x,float),(ytrain,ycal,pcal))
    if not len(y) or y.shape!=p.shape or not len(yt) or not all(np.isfinite(v).all() for v in (yt,y,p)):raise ValueError("Calibration arrays")
    s=scale(yt);raw=float(np.mean(y-p));off=float(np.clip(raw,-CAP*s,CAP*s));center=float(p.mean())
    var=float(np.mean((p-center)**2));slope_raw=float(np.mean((p-center)*(y-y.mean()))/var) if var>1e-12 else 1.
    slope=float(np.clip(slope_raw,*SLOPES))
    return dict(reference_scale=s,raw_offset=raw,offset=off,offset_capped=bool(raw!=off),center=center,slope_raw=slope_raw,slope=slope,slope_capped=bool(slope!=slope_raw),bias_ratio=abs(raw)/s,bias_trigger=abs(raw)/s>=BIAS_TRIGGER)

def apply_calibration(p,c,kind):
    p=np.asarray(p,float)
    if kind=="bias":raw=p+c["offset"]
    elif kind=="affine":raw=c["center"]+c["offset"]+c["slope"]*(p-c["center"])
    else:raise ValueError("Unknown calibration")
    return np.maximum(raw,0.),int(np.sum(raw<0))

def get_history(history,year):
    if year not in EVAL_YEARS or not len(history) or history.year.max()>=year or set(history.year)!=set(range(2011,year)):raise ValueError("History must be complete preceding years only")
    if history.duplicated(["year","source_row"]).any():raise ValueError("Duplicate history rows")
    lag=history.year<=year-2;cal=history.year==year-1
    if not lag.any() or not cal.any():raise ValueError("Missing prior year")
    return lag,cal

def predict_year(history,Xfuture,year,target,learner):
    """No test targets accepted: only strictly prior labeled rows and feature frame."""
    lag,cal=get_history(history,year)
    if tuple(Xfuture.columns)!=FEATURES or not np.isfinite(Xfuture.to_numpy()).all():raise ValueError("Invalid future feature frame")
    X=features(history);y=history[target];out={};calout=[]
    def add(name,p,train,calyear=None,nclip=0):
        if name in out:raise ValueError("Duplicate method")
        out[name]=(np.asarray(p,float),dict(train_start_year=int(history.loc[train,"year"].min()),train_last_year=int(history.loc[train,"year"].max()),train_n=int(train.sum()),calibration_year=calyear,negative_predictions_clipped=int(nclip)))
    def fit(mask):
        obj=model(learner).fit(X.loc[mask],y.loc[mask])
        def pred(x):
            raw=obj.predict(x);return np.maximum(raw,0.),int(np.sum(raw<0))
        return pred
    if learner in LEARNERS:
        lagmodel=fit(lag);p,n=lagmodel(Xfuture);pcal,_=lagmodel(X.loc[cal])
        c=calibration(y.loc[lag],y.loc[cal],pcal)
        maxjs=max(distributions(X.loc[lag,f],X.loc[cal,f])["js_divergence"] for f in FEATURES)
        flag=maxjs>=JSD_TRIGGER;trigger=bool(flag or c["bias_trigger"])
        calout.append(dict(family="lagged",train_last_year=year-2,calibration_year=year-1,calibration_n=int(cal.sum()),max_feature_jsd=maxjs,feature_trigger=flag,gated_trigger=trigger,**c))
        add("lagged",p,lag,nclip=n)
        q,nclip=apply_calibration(p,c,"bias");add("lagged_bias",q,lag,year-1,nclip)
        add("lagged_gated_bias",q if trigger else p,lag,year-1,nclip if trigger else n)
        q,nclip=apply_calibration(p,c,"affine");add("lagged_affine",q,lag,year-1,nclip)
        allmask=history.year<year;pred=fit(allmask);q,k=pred(Xfuture);add("expanding",q,allmask,nclip=k)
        pred=fit(cal);q,k=pred(Xfuture);add("last_year_only",q,cal,nclip=k)
    if year>=2014:
        frozen=history.year<=2013;pred=fit(frozen);q,k=pred(Xfuture);add("frozen_v01",q,frozen,nclip=k)
        # 2015 can use 2014 labels; 2014 has no post-fit labeled year.
        if year==2015 and learner in LEARNERS:
            pcal,_=pred(X.loc[cal]);c=calibration(y.loc[frozen],y.loc[cal],pcal)
            maxjs=max(distributions(X.loc[frozen,f],X.loc[cal,f])["js_divergence"] for f in FEATURES)
            calout.append(dict(family="frozen_v01",train_last_year=2013,calibration_year=2014,calibration_n=int(cal.sum()),max_feature_jsd=maxjs,feature_trigger=maxjs>=JSD_TRIGGER,gated_trigger=bool(maxjs>=JSD_TRIGGER or c["bias_trigger"]),**c))
            q,nclip=apply_calibration(q,c,"bias");add("frozen_v01_bias",q,frozen,2014,nclip)
    return out,calout

def rows_block_delta(a,b,block,draws=DRAWS):
    # Identical keys; preserve year membership and file-row blocks without
    # asserting timestamps or an inferential confidence interval.
    x=a.merge(b,on=["year","source_row"],suffixes=("_a","_b"),validate="one_to_one")
    if len(x)!=len(a) or len(x)!=len(b) or not np.array_equal(x.actual_a,x.actual_b):raise ValueError("Unpaired predictions")
    groups=[]
    for _,g in x.sort_values(["year","source_row"]).groupby("year",sort=True):
        groups.append(((g.predicted_a-g.actual_a).to_numpy()**2,(g.predicted_b-g.actual_b).to_numpy()**2))
    rng=np.random.default_rng(SEED+block);out=[]
    for _ in range(draws):
        v=w=0.;n=0
        for ea,eb in groups:
            ix=block_indices(len(ea),block,rng);v+=ea[ix].sum();w+=eb[ix].sum();n+=len(ix)
        out.append(np.sqrt(v/n)-np.sqrt(w/n))
    return dict(block_rows=block,draws=draws,delta_rmse_p025=float(np.quantile(out,.025)),delta_rmse_median=float(np.median(out)),delta_rmse_p975=float(np.quantile(out,.975)))

def run(root=ROOT,output=None):
    root=Path(root);out=Path(output) if output is not None else root/"results/v0.2";out.mkdir(parents=True,exist_ok=True)
    reg,regsha=registry(root)
    d=load_source(root/"data/uci551_original.zip",root/"data/source_manifest.json")
    if sha((root/"data/uci551_original.zip").read_bytes())!=reg["source_sha256"]:raise ValueError("Source registry")
    predframes=[];calrows=[];drift=[];annual=[]
    for year in EVAL_YEARS:
        hist=d[d.year<year].copy();test=d[d.year==year].copy();Xh=features(hist);Xt=features(test.drop(columns=list(TARGETS)));lag,cal=get_history(hist,year)
        # Current-year target drift is computed only as a retrospective outcome.
        for kind,names,reference,calibration_frame,evaluation in (
            ("feature",FEATURES,Xh.loc[lag],Xh.loc[cal],Xt),
            ("target",TARGETS,hist.loc[lag],hist.loc[cal],test)):
            for name in names:
                for period,cur in (("prior_calibration",calibration_frame),("evaluation_retrospective",evaluation)):
                    drift.append(dict(prediction_year=year,comparison_year=year-1 if period=="prior_calibration" else year,reference_last_year=year-2,kind=kind,variable=name,period=period,**distributions(reference[name],cur[name])))
        for t in TARGETS:
            # One fixed threshold per year/target, not method-dependent; for
            # 2014/15 use identical v0.1 development data.
            th=float(hist.loc[hist.year<=min(2013,year-1),t].quantile(.9))
            for learner in (("mean",)+LEARNERS if year>=2014 else LEARNERS):
                preds,cals=predict_year(hist,Xt,year,t,learner)
                for c in cals:calrows.append(dict(year=year,target=t,model=learner,**c))
                for method,(p,meta) in preds.items():
                    if len(p)!=len(test) or not np.isfinite(p).all() or np.min(p)<0:raise ValueError("Invalid predictions")
                    f=pd.DataFrame(dict(year=year,source_row=test.source_row.to_numpy(),target=t,model=learner,method=method,actual=test[t].to_numpy(),predicted=p,train_p90=th,train_start_year=meta["train_start_year"],train_last_year=meta["train_last_year"],train_n=meta["train_n"],calibration_year=meta["calibration_year"]))
                    predframes.append(f)
                    annual.append(dict(period="development" if year==2013 else "evaluation_reused",year=year,target=t,model=learner,method=method,train_p90=th,**meta,**score(f.actual,f.predicted,th)))
    preds=pd.concat(predframes,ignore_index=True);metrics=pd.DataFrame(annual);pool=[];sensitivity=[]
    ev=preds[preds.year>=2014]
    for (t,learner,method),g in ev.groupby(["target","model","method"],sort=True):
        if set(g.year)!={2014,2015}:continue
        if len(g)!=14542 or g.train_p90.nunique()!=1:raise ValueError("Pooled coverage")
        pool.append(dict(target=t,model=learner,method=method,period="evaluation_reused_2014_2015",train_p90=float(g.train_p90.iloc[0]),**score(g.actual,g.predicted,g.train_p90.iloc[0])))
    # Same-row paired descriptive sensitivity: each comparison defined in advance.
    comparisons=(("lagged_bias","lagged"),("lagged_gated_bias","lagged"),("lagged_affine","lagged"),("expanding","frozen_v01"),("last_year_only","expanding"))
    for t in TARGETS:
        for learner in LEARNERS:
            q=ev[(ev.target==t)&(ev.model==learner)]
            for a,b in comparisons:
                arows,brows=q[q.method==a],q[q.method==b]
                for block in BLOCKS:sensitivity.append(dict(target=t,model=learner,method=a,reference=b,**rows_block_delta(arows,brows,block)))
    if preds.duplicated(["year","source_row","target","model","method"]).any():raise ValueError("Duplicate prediction")
    if not (preds.train_last_year<preds.year).all() or not (preds.calibration_year.dropna()<preds.loc[preds.calibration_year.notna(),"year"]).all():raise ValueError("Temporal leakage")
    pd.DataFrame(drift).to_csv(out/"distribution_shift.csv",index=False);pd.DataFrame(calrows).to_csv(out/"calibration_parameters.csv",index=False)
    metrics.to_csv(out/"annual_metrics.csv",index=False);pd.DataFrame(pool).to_csv(out/"pooled_metrics.csv",index=False)
    pd.DataFrame(sensitivity).to_csv(out/"paired_row_block_sensitivity.csv",index=False)
    preds.to_csv(out/"predictions.csv",index=False)
    manifest=dict(protocol=PROTOCOL,registry_sha256=regsha,original_zip_sha256=reg["source_sha256"],baseline_commit=reg["baseline_commit"],source_rows=len(d),prediction_rows=len(preds),development_year=2013,evaluation_years=[2014,2015],evaluation_previously_seen=True,features=list(FEATURES),labels_available="complete prior calendar years only",python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,script_sha256=sha(Path(__file__).read_bytes()))
    (out/"run_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(pd.DataFrame(pool)[["target","model","method","rmse","bias"]].to_string(index=False))
    return metrics
if __name__=="__main__":run()
