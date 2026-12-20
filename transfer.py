"""Fixed v0.4 multi-state transfer; numerical guards are not regulatory limits."""
import json, hashlib, platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from scipy.special import expit,logit
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from study import ROOT,sha,model
from external_benchmark import eligible,load_external,xfeatures,split,FEATURES,metrics
from uncertainty import abs_quantile
from acquire_transfer import acquire

MODELS=('mean','raw_hgb','bounded_ridge','bounded_hgb','partial_pool_ridge')
POLICIES=('all','marginal_support','knn50','knn70','knn90','knn95')
QUANTILES=(.5,.7,.9,.95)
METHODS=('pooled','worst_calibration_site')
MIN_SITE=100
K=20
EPS=.001
UPPER_FACTOR=1.25
L2_GLOBAL=10.
L2_SITE=500.
FEATURE_CONT=FEATURES[:3]

def read_protocol(root):
    path=Path(root)/'data/benchmarks/v04_transfer_protocol.json';r=json.loads(path.read_text())
    if (r['protocol']!='TEB-v0.4-bounded-selective-transfer-v1' or r['point_models']!=list(MODELS) or r['policies']!=list(POLICIES) or r['bounds']['upper_training_max_multiplier']!=UPPER_FACTOR or r['bounds']['link_epsilon']!=EPS or r['partial_pool']['global_l2']!=L2_GLOBAL or r['partial_pool']['facility_l2']!=L2_SITE or r['ood']['neighbors']!=K or r['ood']['threshold_calibration_quantiles']!=list(QUANTILES) or r['intervals']['min_site_rows']!=MIN_SITE or r['intervals']['strategies']!=list(METHODS) or [s['state'] for s in r['sources']]!=['ME','NH']):raise ValueError('Frozen protocol mismatch')
    return r,sha(path.read_bytes())

def load_states(root):
    root=Path(root);reg,_=read_protocol(root);receipts=acquire(root);frames=[];counts=[]
    for src in reg['sources']:
        f=root/'data/external'/src['file'];raw=pd.read_csv(f,dtype={'Facility ID':str,'Unit ID':str},low_memory=False)
        a,c=eligible(raw,src['year'],src['state']);a['state']=src['state'];frames.append(a)
        counts.extend(dict(state=src['state'],**row) for row in c)
    d=pd.concat(frames,ignore_index=True)
    return d,pd.DataFrame(counts),receipts

def site_ids(d):
    return d.state.astype(str)+':'+d.facility.astype(str)

def valid_fit(tr):
    if set(tr.state)!={'DE'} or set(tr.year)!={2023} or tr.date.max()>=pd.Timestamp('2023-10-01') or len(tr)<MIN_SITE:raise ValueError('Training must be pre-cut DE 2023')
    if not np.isfinite(tr.actual).all() or (tr.actual<0).any() or tr.actual.max()<=0:raise ValueError('Invalid training targets')

def target_cap(tr):
    return UPPER_FACTOR*float(tr.actual.max())

def bounded_target(y,cap):
    return logit(np.clip(np.asarray(y,dtype=float)/cap,EPS,1-EPS))

class PartialPool:
    """Penalized logit regression with facility intercept deviations; unseen=0."""
    def fit(self,X,y,sites):
        self.scaler=StandardScaler().fit(X)
        self.sites=tuple(sorted(set(sites)))
        D=self.design(X,sites)
        lam=np.r_[0,np.full(X.shape[1],L2_GLOBAL),np.full(len(self.sites),L2_SITE)]
        self.coef=np.linalg.solve(D.T@D+np.diag(lam),D.T@np.asarray(y,float))
        return self
    def design(self,X,sites):
        sites=np.asarray(sites,dtype=str)
        if len(X)!=len(sites):raise ValueError('Facility identity length')
        return np.column_stack([np.ones(len(X)),self.scaler.transform(X),*(sites==s for s in self.sites)])
    def predict(self,X,sites):
        return self.design(X,sites)@self.coef

class TransferModel:
    def fit(self,tr,name):
        valid_fit(tr)
        if name not in MODELS:raise ValueError(name)
        self.name=name;self.cap=target_cap(tr);self.mean=float(tr.actual.mean())
        X=xfeatures(tr)
        if name=='mean':self.model=None
        elif name=='raw_hgb':self.model=model('hist_gradient_boosting').fit(X,tr.actual)
        elif name=='partial_pool_ridge':self.model=PartialPool().fit(X,bounded_target(tr.actual,self.cap),site_ids(tr))
        else:
            learner='ridge' if name=='bounded_ridge' else 'hist_gradient_boosting'
            self.model=model(learner).fit(X,bounded_target(tr.actual,self.cap))
        return self
    def predict(self,d):
        # features + site identity only; no targets, dates, or state used in global model
        X=xfeatures(d)
        if self.name=='mean':p=np.full(len(X),self.mean)
        elif self.name=='raw_hgb':p=np.maximum(0,self.model.predict(X))
        elif self.name=='partial_pool_ridge':p=self.cap*expit(self.model.predict(X,site_ids(d)))
        else:p=self.cap*expit(self.model.predict(X))
        if not np.isfinite(p).all() or (p<0).any():raise ValueError('Invalid output')
        if self.name.startswith('bounded') or self.name=='partial_pool_ridge':
            if (p>self.cap).any():raise ValueError('Empirical bound violation')
        return p

class TypeKNN:
    """Within-type robust standardized kth-neighbor distance."""
    def fit(self,tr):
        valid_fit(tr);X=xfeatures(tr);self.refs={}
        for t,g in tr.groupby('unit_type'):
            a=X.loc[g.index,list(FEATURE_CONT)].to_numpy()
            if len(a)<K:continue
            center=np.median(a,axis=0);q=np.quantile(a,[.25,.75],axis=0);scale=np.maximum(q[1]-q[0],1e-6)
            nn=NearestNeighbors(n_neighbors=K,n_jobs=1,algorithm='kd_tree').fit((a-center)/scale)
            self.refs[t]=(center,scale,nn)
        if not self.refs:raise ValueError('No supported unit types')
        self.low=X.min();self.high=X.max()
        return self
    def score(self,d):
        X=xfeatures(d);out=np.full(len(X),np.inf)
        for t,(center,scale,nn) in self.refs.items():
            mask=(d.unit_type==t).to_numpy()
            if mask.any():
                a=X.loc[mask,list(FEATURE_CONT)].to_numpy()
                out[mask]=nn.kneighbors((a-center)/scale,return_distance=True)[0][:,-1]
        outside=(X.lt(self.low)|X.gt(self.high)).any(axis=1).to_numpy()
        return out,outside

def thresholds(cal_scores):
    if not np.isfinite(cal_scores).all():raise ValueError('Unsupported calibration type')
    return dict(zip(POLICIES[2:],np.quantile(cal_scores,QUANTILES,method='higher')))

def select(scores,outside,qs,policy):
    if policy=='all':return np.ones(len(scores),bool)
    if policy=='marginal_support':return ~np.asarray(outside,bool)&np.isfinite(scores)
    if policy not in qs:raise ValueError(policy)
    return np.isfinite(scores)&(scores<=qs[policy])

def radii(y,p,sites):
    err=abs(np.asarray(y)-np.asarray(p));sites=np.asarray(sites)
    q=abs_quantile(err,.9)
    site_q={s:abs_quantile(err[sites==s],.9) for s in sorted(set(sites)) if (sites==s).sum()>=MIN_SITE}
    # Worst qualifying historical site cannot narrow pooled interval.
    return {'pooled':q,'worst_calibration_site':max([q,*site_q.values()])},site_q

def summarize(p):
    rows=[]
    for (scenario,name,interval),g in p.groupby(['scenario','model','interval'],sort=True):
        # full row metrics and selective performance (same test universe)
        for field in ('all','state','facility','unit_type'):
            groups=[('all',g)] if field=='all' else g.groupby(field,sort=True)
            for value,z in groups:
                for pol in POLICIES:
                    accepted=z[ z[pol] ]
                    info=dict(scenario=scenario,model=name,interval=interval,group=field,group_value=str(value),policy=pol,total_n=len(z),accepted_n=len(accepted),retained=len(accepted)/len(z),true_above_cap_n=int((z.actual>z.point_cap).sum()),accepted_above_cap_n=int((accepted.actual>accepted.point_cap).sum()))
                    if len(accepted):
                        info.update(metrics(accepted))
                        info['high_tail_n']=int((accepted.actual>=accepted.train_p90).sum())
                        info['false_reassurance_n']=int(((accepted.actual>=accepted.train_p90)&(accepted.upper<accepted.train_p90)).sum())
                    else:info.update(dict(n=0,rmse=np.nan,mae=np.nan,bias=np.nan,coverage=np.nan,mean_width=np.nan,interval_score=np.nan,high_tail_n=0,false_reassurance_n=0))
                    rows.append(info)
    return pd.DataFrame(rows)

def summarize_fallback(p):
    rows=[]
    for (scenario,name),g in p[p.interval=='pooled'].groupby(['scenario','model'],sort=True):
        for field in ('all','state','facility'):
            for value,z in ([('all',g)] if field=='all' else g.groupby(field,sort=True)):
                q=np.where(z.knn90,z.predicted,z.train_mean);e=q-z.actual
                rows.append(dict(scenario=scenario,model=name,group=field,group_value=str(value),n=len(z),fallback_n=int((~z.knn90).sum()),rmse=float(np.sqrt(np.mean(e**2))),mae=float(np.mean(abs(e))),max_prediction=float(q.max())))
    return pd.DataFrame(rows)

def fold_specs(de,new):
    for sc,f in [('de_temporal',None)]+[('de_unseen_facility',f) for f in sorted(de.loc[de.year==2024,'facility'].unique())]:
        tr,c,te=split(de,'temporal' if f is None else 'unseen_facility',f)
        yield sc, 'all' if f is None else 'DE:'+f,tr,c,te
    tr,c,_=split(de,'temporal')
    if len(new):
        if set(new.state)&{'DE'} or set(new.year)!={2024} or set(site_ids(new))&set(site_ids(tr)):raise ValueError('New-state leakage')
        yield 'new_states','ME_NH',tr,c,new

def run(root=ROOT,output=None,development_only=False):
    root=Path(root);reg,rsha=read_protocol(root);out=Path(output) if output else root/'results/v0.4-transfer';out.mkdir(parents=True,exist_ok=True)
    de,counts=load_external(root);de['state']='DE'
    if development_only:new=de.iloc[:0];nc=pd.DataFrame();receipts=[]
    else:new,nc,receipts=load_states(root)
    counts['state']='DE';counts=pd.concat([counts,nc],ignore_index=True)
    predictions=[];calibration=[];folds=[];site_effects=[];rad=[]
    cols=['state','year','facility','unit','unit_type','date','hour','actual']
    # Preserve source facility key as state-prefixed str within evidence.
    for scenario,fold,tr,c,te in fold_specs(de,new):
        if set(c.state)!={'DE'} or c.date.min()<pd.Timestamp('2023-10-01') or c.date.max()>=te.date.min():raise ValueError('Temporal leakage')
        ood=TypeKNN().fit(tr);cs,co=ood.score(c);ts,to=ood.score(te);qs=thresholds(cs);p90=float(tr.actual.quantile(.9))
        fc=dict(scenario=scenario,fold=fold,train_n=len(tr),calibration_n=len(c),test_n=len(te),train_sites=';'.join(sorted(set(site_ids(tr)))),calibration_sites=';'.join(sorted(set(site_ids(c)))),test_sites=';'.join(sorted(set(site_ids(te)))),train_last_date=str(tr.date.max().date()),calibration_first_date=str(c.date.min().date()),calibration_last_date=str(c.date.max().date()),point_cap=target_cap(tr),train_mean=float(tr.actual.mean()),train_p90=p90,**{f'threshold_{k}':float(v) for k,v in qs.items()})
        folds.append(fc)
        for name in MODELS:
            m=TransferModel().fit(tr,name)
            pc=m.predict(c.drop(columns='actual'));pt=m.predict(te.drop(columns='actual'))
            qr,site_q=radii(c.actual,pc,site_ids(c))
            if name=='partial_pool_ridge':
                for s,e in zip(m.model.sites,m.model.coef[-len(m.model.sites):]):site_effects.append(dict(scenario=scenario,fold=fold,facility=s,logit_offset=float(e),training_rows=int((site_ids(tr)==s).sum())))
            for s,q in site_q.items():rad.append(dict(scenario=scenario,fold=fold,model=name,facility=s,calibration_n=int((site_ids(c)==s).sum()),radius=q))
            ca=c[cols].copy();ca['facility']=site_ids(c);ca['scenario']=scenario;ca['fold']=fold;ca['model']=name;ca['predicted']=pc;ca['ood_score']=cs;ca['outside_marginal']=co;calibration.append(ca)
            for method in METHODS:
                q=qr[method];a=te[cols].copy();a['facility']=site_ids(te)
                a['scenario']=scenario;a['fold']=fold;a['model']=name;a['interval']=method;a['predicted']=pt;a['radius']=q;a['lower']=np.maximum(0,pt-q);a['upper']=pt+q
                a['ood_score']=ts;a['outside_marginal']=to;a['point_cap']=m.cap;a['train_mean']=m.mean;a['train_p90']=p90
                for pol in POLICIES:a[pol]=select(ts,to,qs,pol)
                predictions.append(a)
    p=pd.concat(predictions,ignore_index=True);c=pd.concat(calibration,ignore_index=True);summary=summarize(p)
    p.to_csv(out/'predictions.csv',index=False);c.to_csv(out/'calibration_predictions.csv',index=False)
    summary.to_csv(out/'metrics.csv',index=False);summarize_fallback(p).to_csv(out/'fallback_metrics.csv',index=False)
    pd.DataFrame(folds).to_csv(out/'folds.csv',index=False);pd.DataFrame(rad).to_csv(out/'site_radii.csv',index=False);pd.DataFrame(site_effects).to_csv(out/'site_effects.csv',index=False)
    counts.to_csv(out/'filter_counts.csv',index=False)
    d=pd.concat([de,new]);d.groupby(['state','year','facility','facility_name','unit','unit_type']).size().rename('rows').reset_index().to_csv(out/'unit_coverage.csv',index=False)
    # Equal facility weights on accepted subsets, with zero-retention sites explicit.
    z=summary[summary.group=='facility'];macro=z.groupby(['scenario','model','interval','policy'],sort=True).agg(sites=('group_value','size'),sites_with_predictions=('rmse','count'),mean_site_retained=('retained','mean'),mean_site_rmse=('rmse','mean'),mean_site_coverage=('coverage','mean'),worst_site_coverage=('coverage','min')).reset_index();macro.to_csv(out/'site_macro_metrics.csv',index=False)
    (out/'source_receipt.json').write_text(json.dumps(receipts,indent=2)+'\n')
    manifest=dict(protocol=reg['protocol'],protocol_sha256=rsha,script_sha256=sha(Path(__file__).read_bytes()),development_only=development_only,source_de_rows=len(de),source_new_rows=len(new),prediction_rows=len(p),calibration_rows=len(c),models=list(MODELS),python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__)
    (out/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(summary.query("group=='all' and interval=='pooled' and policy in ['all','knn90']")[['scenario','model','policy','total_n','retained','rmse','coverage','mean_width']].to_string(index=False))
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--development-only',action='store_true');parser.add_argument('--output');args=parser.parse_args()
    run(output=args.output,development_only=args.development_only)
