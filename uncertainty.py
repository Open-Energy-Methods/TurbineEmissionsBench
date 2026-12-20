"""Chronological empirical interval stress test: not exchangeability-guaranteed."""
import json,platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from study import ROOT,YEARS,FEATURES,TARGETS,load_source,features,model,sha,score,support
from shift_recalibration import calibration,apply_calibration

YEVAL=(2013,2014,2015)
LEARNERS=('ridge','hist_gradient_boosting')
VARIANTS=('raw','affine','log1p')
LEVELS=(.8,.9,.95)
METHODS=('global','regime')
REGIME_FEATURES=('TEY_source','ambient_temperature_K')
MIN_CAL=100

def read_protocol(root):
    p=Path(root)/'data/benchmarks/v03_uncertainty_protocol.json'
    r=json.loads(p.read_text())
    expect=dict(protocol='TEB-v0.3-chronological-uncertainty-v1',development_year=2013,reused_evaluation_years=[2014,2015],learners=list(LEARNERS),point_variants=list(VARIANTS),nominal_coverage=list(LEVELS),intervals=list(METHODS),regime_features=list(REGIME_FEATURES),regime_quantiles=[1/3,2/3],min_calibration_rows=MIN_CAL,evaluation_previously_seen=True)
    if any(r.get(k)!=v for k,v in expect.items()):raise ValueError('Protocol mismatch')
    return r,sha(p.read_bytes())

def split_history(d,year):
    hist=d[d.year<year]
    if year not in YEVAL or set(hist.year)!=set(range(2011,year)):raise ValueError('Missing prior years')
    base=hist[hist.year<=year-2]
    c=hist[hist.year==year-1].sort_values('source_row')
    if len(c)!=YEARS[year-1] or len(base)!=sum(YEARS[y] for y in range(2011,year-1)):raise ValueError('Incomplete training or calibration years')
    return base,c.iloc[:len(c)//2],c.iloc[len(c)//2:]

def regime_edges(X):
    edges={f:np.quantile(X[f],[1/3,2/3]) for f in REGIME_FEATURES}
    if any(e[0]>=e[1] for e in edges.values()):raise ValueError('Degenerate regime cuts')
    return edges

def regimes(X,edges):
    a,b=[np.searchsorted(edges[f],X[f],side='right') for f in REGIME_FEATURES]
    return a*3+b

def abs_quantile(residuals,coverage):
    """Finite-sample split-conformal order statistic; no guarantee under shift."""
    a=np.asarray(residuals,float)
    if not len(a) or not np.isfinite(a).all() or (a<0).any() or not 0<coverage<1:raise ValueError('Invalid residual sample/coverage')
    k=int(np.ceil((len(a)+1)*coverage))
    if k>len(a):raise ValueError('Insufficient calibration sample for finite radius')
    return float(np.partition(a,k-1)[k-1])

def interval_radii(resid,calreg,testreg,coverage,method):
    resid=np.asarray(resid);calreg=np.asarray(calreg);testreg=np.asarray(testreg)
    if resid.shape!=calreg.shape or not np.isin(calreg,np.arange(9)).all() or not np.isin(testreg,np.arange(9)).all():raise ValueError('Invalid regime arrays')
    q=abs_quantile(resid,coverage)
    if method=='global':return np.full(len(testreg),q),np.full(len(testreg),len(resid)),np.zeros(len(testreg),bool)
    if method!='regime':raise ValueError('Unknown interval method')
    counts=np.bincount(calreg,minlength=9);qs=np.full(9,q)
    for i in range(9):
        if counts[i]>=MIN_CAL:qs[i]=abs_quantile(resid[calreg==i],coverage)
    fallback=counts[testreg]<MIN_CAL
    return qs[testreg],np.where(fallback,len(resid),counts[testreg]),fallback

def predict_points(base,affine_cal,interval_X,test_X,target,learner,variant):
    """No interval or evaluation labels enter fitting; affine uses disjoint first half."""
    X=features(base);y=base[target]
    if variant not in VARIANTS or learner not in LEARNERS:raise ValueError('Unknown point model')
    if any(tuple(z.columns)!=FEATURES for z in (interval_X,test_X)):raise ValueError('Feature-only calibration/evaluation expected')
    if base.year.max()>=affine_cal.year.min():raise ValueError('Affine label chronology')
    obj=model(learner).fit(X,np.log1p(y) if variant=='log1p' else y)
    def p(z):
        raw=obj.predict(z)
        if variant=='log1p':raw=np.expm1(raw)
        if not np.isfinite(raw).all():raise ValueError('Nonfinite predictions')
        return np.maximum(raw,0)
    pc,pt=p(interval_X),p(test_X)
    if variant=='affine':
        c=calibration(y,affine_cal[target],p(features(affine_cal)))
        pc,_=apply_calibration(pc,c,'affine');pt,_=apply_calibration(pt,c,'affine')
    return pc,pt

def interval_scores(g,coverage):
    y=g.actual.to_numpy();p=g.predicted.to_numpy();lo=g.lower.to_numpy();hi=g.upper.to_numpy()
    a=1-coverage;covered=(y>=lo)&(y<=hi);tail=y>=g.train_p90.to_numpy()
    below=hi<g.train_p90.to_numpy();above=lo>=g.train_p90.to_numpy();uncertain=~(below|above)
    width=hi-lo;winkler=width+2/a*(np.maximum(lo-y,0)+np.maximum(y-hi,0))
    return dict(n=len(g),rmse=float(np.sqrt(np.mean((p-y)**2))),mae=float(np.mean(abs(p-y))),bias=float(np.mean(p-y)),coverage=float(covered.mean()),mean_width=float(width.mean()),mean_interval_score=float(winkler.mean()),lower_miss=float((y<lo).mean()),upper_miss=float((y>hi).mean()),tail_n=int(tail.sum()),tail_coverage=float(covered[tail].mean()) if tail.any() else np.nan,definite_high_n=int(above.sum()),definite_high_precision=float(tail[above].mean()) if above.any() else np.nan,false_reassurance_n=int((below&tail).sum()),false_reassurance_rate_among_tail=float((below&tail).sum()/tail.sum()) if tail.any() else np.nan,uncertain_fraction=float(uncertain.mean()),fallback_fraction=float(g.fallback.mean()))

def summarize(pred):
    rows=[];keys=['year','target','model','variant','method','nominal']
    for k,g in pred.groupby(keys,sort=True):
        info=dict(zip(keys,k))
        rows.append(dict(**info,group='all',group_value='all',**interval_scores(g,info['nominal'])))
        if info['nominal']==.9:
            for field in ('regime','outside_train'):
                for v,s in g.groupby(field,sort=True):
                    rows.append(dict(**info,group=field,group_value=str(v),**interval_scores(s,info['nominal'])))
    return pd.DataFrame(rows)

def run(root=ROOT,output=None):
    root=Path(root);out=Path(output) if output else root/'results/v0.3-uncertainty';out.mkdir(parents=True,exist_ok=True)
    reg,regsha=read_protocol(root);source=root/'data/uci551_original.zip'
    d=load_source(source,root/'data/source_manifest.json')
    if sha(source.read_bytes())!=reg['source_sha256']:raise ValueError('Source protocol mismatch')
    predictions=[];calibration_rows=[];cuts=[]
    for year in YEVAL:
        base,cfit,cint=split_history(d,year);te=d[d.year==year]
        Xb=features(base);Xc=features(cint.drop(columns=list(TARGETS)));Xt=features(te.drop(columns=list(TARGETS)))
        edges=regime_edges(Xb);cr,tr=regimes(Xc,edges),regimes(Xt,edges)
        supportflag=support(Xb,Xt).any(axis=1).to_numpy()
        for f,e in edges.items():cuts.append(dict(year=year,feature=f,lower=float(e[0]),upper=float(e[1]),base_n=len(base),base_last_year=year-2,affine_n=len(cfit),interval_n=len(cint),interval_first_row=int(cint.source_row.min())))
        for t in TARGETS:
            p90=float(d.loc[d.year<=min(2013,year-1),t].quantile(.9))
            for learner in LEARNERS:
                for variant in VARIANTS:
                    pc,pt=predict_points(base,cfit,Xc,Xt,t,learner,variant)
                    resid=abs(cint[t].to_numpy()-pc)
                    calibration_rows.append(pd.DataFrame(dict(year=year,calibration_year=year-1,source_row=cint.source_row.to_numpy(),target=t,model=learner,variant=variant,actual=cint[t].to_numpy(),predicted=pc,regime=cr)))
                    for nominal in LEVELS:
                        for method in METHODS:
                            q,n,fb=interval_radii(resid,cr,tr,nominal,method)
                            predictions.append(pd.DataFrame(dict(year=year,source_row=te.source_row.to_numpy(),target=t,model=learner,variant=variant,method=method,nominal=nominal,regime=tr,outside_train=supportflag,actual=te[t].to_numpy(),predicted=pt,radius=q,lower=np.maximum(0.,pt-q),upper=pt+q,calibration_n=n,fallback=fb,train_p90=p90,base_last_year=year-2,affine_fit_year=year-1 if variant=='affine' else None,interval_calibration_year=year-1)))
    pred=pd.concat(predictions,ignore_index=True);cal=pd.concat(calibration_rows,ignore_index=True)
    summarize(pred).to_csv(out/'metrics.csv',index=False)
    pred.to_csv(out/'predictions.csv',index=False);cal.to_csv(out/'calibration_predictions.csv',index=False)
    pd.DataFrame(cuts).to_csv(out/'regime_cuts.csv',index=False)
    manifest=dict(protocol=reg['protocol'],protocol_sha256=regsha,original_zip_sha256=reg['source_sha256'],source_n=len(d),prediction_n=len(pred),calibration_n=len(cal),evaluation_previously_seen=True,python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,script_sha256=sha(Path(__file__).read_bytes()))
    (out/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f"Generated {len(pred):,} interval predictions, {len(cal):,} calibration predictions")
if __name__=='__main__':run()
