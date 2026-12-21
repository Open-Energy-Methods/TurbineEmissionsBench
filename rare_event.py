"""Frozen v0.7 facility-pooled rare-event transfer; scores are research outputs."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures,StandardScaler
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import average_precision_score,roc_auc_score
from study import ROOT,sha
from external_benchmark import eligible,load_external,split,xfeatures
from transfer import load_states,TransferModel,site_ids
from tail_transfer import load_new,protocol as v05_protocol,order_stat
from acquire_rare import acquire

OLD_STATES=('ME','NH','CT','RI')
NEW_STATES=('MA','VT')
FIT_END=pd.Timestamp('2024-04-01')
RISK_END=pd.Timestamp('2024-05-01')
TEST_START=pd.Timestamp('2024-07-01')
END=pd.Timestamp('2025-01-01')
MIN_HIGH=30
MIN_CAL=100
MODELS=('de_reference','pooled_ridge','facility_tail_ridge')
INTERVALS=('pooled_symmetric90','hierarchical_tail_guard')
CLASSIFIERS=('row_logit','facility_tail_logit')
POLICIES=('row_pooled','tail_pooled','tail_hierarchical')
TYPES=('Combined cycle','Combustion turbine')
KEY=['state','facility','unit','unit_type','date','hour','actual']
def read_protocol(root):
    p=Path(root)/'data/benchmarks/v07_rare_event_protocol.json';r=json.loads(p.read_text())
    if (r['protocol']!='TEB-v0.7-hierarchical-rare-event-v1' or r['new_states']!=list(NEW_STATES) or r['point_models']!=list(MODELS) or r['classifiers']!=list(CLASSIFIERS) or r['warning_policies']!=list(POLICIES) or r['ridge_penalty']!=10 or r['logistic_C']!=.25 or r['score_round_decimals']!=8):raise ValueError('Frozen protocol mismatch')
    return r,sha(p.read_bytes())

def split_prior(de,old):
    tr,dc,_=split(de,'temporal')
    a=old[(old.date>=pd.Timestamp('2024-01-01'))&(old.date<FIT_END)]
    rc=old[(old.date>=FIT_END)&(old.date<RISK_END)]
    tc=old[(old.date>=RISK_END)&(old.date<TEST_START)]
    te=old[(old.date>=TEST_START)&(old.date<END)]
    fit=pd.concat([tr,a],ignore_index=True)
    if set(fit.state)-set(('DE',*OLD_STATES)) or set(rc.state)-set(OLD_STATES) or set(tc.state)-set(OLD_STATES):raise ValueError('Train/cal state mismatch')
    if not (fit.date.max()<rc.date.min() and rc.date.max()<tc.date.min() and tc.date.max()<te.date.min()):raise ValueError('Temporal leakage')
    return tr,dc,fit,rc,tc,te

def rare_weights(d,p90):
    h=(d.actual>=p90).to_numpy();n=int(h.sum())
    if not n or n==len(h):raise ValueError('Insufficient training classes')
    fac=site_ids(d);counts=fac.value_counts();w=fac.map(1/counts).to_numpy(float)
    factor=min(20.,np.sqrt((len(h)-n)/n));w[h]*=factor;return w/w.mean(),factor

def pipeline(last):
    return make_pipeline(PolynomialFeatures(degree=2,include_bias=False),StandardScaler(),last)

class Point:
    def fit(self,d,name,p90):
        if name not in MODELS[1:]:raise ValueError(name)
        self.cap=1.25*float(d.actual.max())
        weights=rare_weights(d,p90)[0] if name=='facility_tail_ridge' else np.ones(len(d))
        self.model=pipeline(Ridge(alpha=10.)).fit(xfeatures(d),d.actual,ridge__sample_weight=weights)
        return self
    def predict(self,d):return np.clip(self.model.predict(xfeatures(d)),0,self.cap)

class Risk:
    def fit(self,d,name,p90):
        if name not in CLASSIFIERS:raise ValueError(name)
        w=rare_weights(d,p90)[0] if name=='facility_tail_logit' else np.ones(len(d))
        self.model=pipeline(LogisticRegression(C=.25,solver='lbfgs',max_iter=2000,tol=1e-8)).fit(xfeatures(d),(d.actual>=p90).astype(int),logisticregression__sample_weight=w)
        return self
    def predict(self,d):return np.round(self.model.predict_proba(xfeatures(d))[:,1],8)

class RiskHierarchy:
    """Global bin -> reported-type bin empirical shrinkage; no site inference."""
    def fit(self,train_score,cal,score,p90):
        # Edges from training only, interior duplicate edges removed.
        self.edges=np.unique(np.quantile(np.asarray(train_score,float),np.arange(1,10)/10,method='higher'))
        self.global_prob={};self.type_prob={};self.global_n={};self.type_n={};self.records=[];bins=self.bin(score)
        h=(cal.actual>=p90).to_numpy();types=cal.unit_type.to_numpy();sites=site_ids(cal).to_numpy()
        if not len(h):raise ValueError('No risk calibration rows')
        for b in range(len(self.edges)+1):
            m=bins==b;n=int(m.sum());k=int((m&h).sum());g=(k+1)/(n+2)
            self.global_prob[b]=g;self.global_n[b]=n;self.records.append(dict(level='global',group='all',unit_type='all',bin=b,n=n,high=k,risk=g))
            for typ in TYPES:
                q=m&(types==typ);tn=int(q.sum());tk=int((q&h).sum());p=(tk+200*g)/(tn+200)
                self.type_prob[(typ,b)]=p;self.type_n[(typ,b)]=tn;self.records.append(dict(level='type',group=typ,unit_type=typ,bin=b,n=tn,high=tk,risk=p))
                for site in sorted(set(sites[q])):
                    z=q&(sites==site);sn=int(z.sum());sk=int((z&h).sum());sp=(sk+200*p)/(sn+200)
                    self.records.append(dict(level='site_diagnostic_only',group=site,unit_type=typ,bin=b,n=sn,high=sk,risk=sp))
        return self
    def bin(self,score):return np.searchsorted(self.edges,np.asarray(score),side='right')
    def predict(self,d,score):
        bins=self.bin(score)
        return np.array([self.type_prob.get((t,int(b)),self.global_prob[int(b)]) for t,b in zip(d.unit_type,bins)])

class PooledSupport:
    def fit(self,tr,cal):
        self.refs={};self.records=[]
        for typ,s in tr.groupby('unit_type'):
            c=cal[cal.unit_type==typ]
            if len(s)<20 or len(c)<MIN_CAL:continue
            X=xfeatures(s).iloc[:,:3].to_numpy();C=xfeatures(c).iloc[:,:3].to_numpy()
            med=np.median(X,axis=0);q=np.quantile(X,[.25,.75],axis=0);scale=np.maximum(q[1]-q[0],1e-6)
            nn=NearestNeighbors(n_neighbors=20,n_jobs=1,algorithm='kd_tree').fit((X-med)/scale)
            cs=nn.kneighbors((C-med)/scale,return_distance=True)[0][:,-1]
            cut=float(np.quantile(cs,.9,method='higher'))
            self.refs[typ]=(med,scale,nn,cut);self.records.append(dict(unit_type=typ,train_n=len(s),cal_n=len(c),cut=cut))
        return self
    def predict(self,d):
        ok=np.zeros(len(d),bool);score=np.full(len(d),np.inf);cut=np.full(len(d),np.nan)
        for typ,(med,scale,nn,lim) in self.refs.items():
            mask=(d.unit_type==typ).to_numpy()
            if mask.any():
                X=xfeatures(d.loc[mask]).iloc[:,:3].to_numpy();z=nn.kneighbors((X-med)/scale,return_distance=True)[0][:,-1]
                score[mask]=z;cut[mask]=lim;ok[mask]=z<=lim
        return ok,score,cut

def recall_cut(score,high):
    v=np.sort(np.asarray(score)[np.asarray(high,bool)])
    if len(v)<MIN_HIGH:return None
    return float(v[int(np.floor(.05*len(v)))])

def warning_cuts(cal,score,p90):
    h=(cal.actual>=p90).to_numpy();pooled=recall_cut(score,h)
    if pooled is None:raise ValueError('Insufficient pooled high events')
    types=cal.unit_type.to_numpy();sites=site_ids(cal).to_numpy();low={};records=[dict(level='global',unit_type='all',site='all',n=len(h),high=int(h.sum()),cut=pooled)]
    for typ in TYPES:
        m=types==typ;tc=recall_cut(score[m],h[m])
        records.append(dict(level='type',unit_type=typ,site='all',n=int(m.sum()),high=int((m&h).sum()),cut=tc))
        vals=[pooled,tc] if tc is not None else []
        for site in sorted(set(sites[m])):
            q=m&(sites==site);sc=recall_cut(score[q],h[q])
            records.append(dict(level='site',unit_type=typ,site=site,n=int(q.sum()),high=int((q&h).sum()),cut=sc))
            if vals and sc is not None:vals.append(sc)
        low[typ]=min(vals) if vals else None
        records.append(dict(level='hierarchical_low',unit_type=typ,site='all',n=int(m.sum()),high=int((m&h).sum()),cut=low[typ]))
    return pooled,low,records

def decisions(d,score,supported,pooled,low,hier):
    c=np.array([np.nan if low.get(t) is None else low[t] for t in d.unit_type])
    if not hier:c=np.full(len(d),pooled)
    available=np.asarray(supported,bool)&np.isfinite(c)
    return np.where(~available,'abstain',np.where(score>=pooled,'alert',np.where(score<c,'low_risk','abstain'))),c

def point_radii(cal,p,p90):
    e=cal.actual.to_numpy()-np.asarray(p);h=cal.actual.to_numpy()>=p90
    if len(e)<MIN_CAL or h.sum()<MIN_HIGH:raise ValueError('Insufficient interval high calibration')
    sym=order_stat(abs(e),.10);dn=max(0.,order_stat(-e,.05));up=max(0.,order_stat(e,.05),order_stat(e[h],.05))
    records=[dict(level='global',unit_type='all',site='all',n=len(e),high=int(h.sum()),down=dn,up=up)]
    types=cal.unit_type.to_numpy();sites=site_ids(cal).to_numpy();rad={}
    for typ in TYPES:
        m=types==typ;d=dn;u=up
        if m.sum()>=MIN_CAL:d=max(d,order_stat(-e[m],.05),0.);u=max(u,order_stat(e[m],.05),0.)
        if (m&h).sum()>=MIN_HIGH:u=max(u,order_stat(e[m&h],.05))
        records.append(dict(level='type',unit_type=typ,site='all',n=int(m.sum()),high=int((m&h).sum()),down=d,up=u))
        for site in sorted(set(sites[m])):
            q=m&(sites==site)
            if (q&h).sum()>=MIN_HIGH:
                su=max(0.,order_stat(e[q&h],.05));u=max(u,su)
                records.append(dict(level='site_high',unit_type=typ,site=site,n=int(q.sum()),high=int((q&h).sum()),down=np.nan,up=su))
        rad[typ]=(d,u);records.append(dict(level='hierarchical',unit_type=typ,site='all',n=int(m.sum()),high=int((m&h).sum()),down=d,up=u))
    return (sym,sym),rad,records

def groups(d):
    yield 'all','all',d
    for f in ('state','facility','unit_type'):
        for k,s in d.groupby(f,sort=True):yield f,k,s
def ratio(a,b):return float(a/b) if b else np.nan
def point_metrics(p):
    rows=[]
    for (scenario,model,method),g in p.groupby(['scenario','model','interval'],sort=True):
        for field,value,z in groups(g):
            e=z.predicted-z.actual;h=z.actual>=z.p90;inside=(z.actual>=z.lower)&(z.actual<=z.upper);s=z.feature_supported
            rows.append(dict(scenario=scenario,model=model,interval=method,group=field,value=value,n=len(z),rmse=float(np.sqrt(np.mean(e**2))),mae=float(np.mean(abs(e))),bias=float(e.mean()),high_n=int(h.sum()),high_mae=float(abs(e[h]).mean()) if h.any() else np.nan,coverage=float(inside.mean()),supported_fraction=float(s.mean()),supported_coverage=ratio((inside&s).sum(),s.sum()),mean_width=float((z.upper-z.lower).mean()),high_upper_miss=ratio((h&(z.actual>z.upper)).sum(),h.sum())))
    return pd.DataFrame(rows)
def warning_metrics(w):
    rows=[]
    for (scenario,policy),g in w.groupby(['scenario','policy'],sort=True):
        for field,value,z in groups(g):
            h=z.actual>=z.p90;al=z.decision=='alert';low=z.decision=='low_risk';a=al|low
            rows.append(dict(scenario=scenario,policy=policy,group=field,value=value,n=len(z),high_n=int(h.sum()),supported_high_n=int((h&a).sum()),high_alert_n=int((h&al).sum()),false_reassurance_n=int((h&low).sum()),high_abstain_n=int((h&~a).sum()),alert_n=int(al.sum()),low_risk_n=int(low.sum()),abstain_n=int((~a).sum()),false_reassurance_rate_all_high=ratio((h&low).sum(),h.sum()),supported_high_alert_recall=ratio((h&al).sum(),(h&a).sum()),alert_precision=ratio((h&al).sum(),al.sum()),low_risk_fraction=float(low.mean()),nonabstain_fraction=float(a.mean())))
    return pd.DataFrame(rows)
def risk_metrics(r):
    rows=[]
    for (scenario,name),g in r.groupby(['scenario','classifier'],sort=True):
        for f,v,z in groups(g):
            h=(z.actual>=z.p90).to_numpy();p=z.risk.to_numpy();s=z.score.to_numpy()
            rows.append(dict(scenario=scenario,classifier=name,group=f,value=v,n=len(z),high_n=int(h.sum()),prevalence=float(h.mean()),mean_risk=float(p.mean()),brier=float(np.mean((p-h)**2)),raw_score_brier=float(np.mean((s-h)**2)),average_precision=float(average_precision_score(h,s)) if h.any() else np.nan,roc_auc=float(roc_auc_score(h,s)) if h.any() and (~h).any() else np.nan))
    return pd.DataFrame(rows)
def gates(w,p,reg):
    rows=[];g=reg['gates']
    for scenario,z in w.groupby('scenario'):
        s=z[z.policy=='tail_hierarchical'];v=s[s.group=='all'].iloc[0];sites=s[s.group=='facility'];point=p[(p.scenario==scenario)&(p.model=='facility_tail_ridge')&(p.interval=='hierarchical_tail_guard')&(p.group=='all')].iloc[0]
        def check(name,value,bound,op,adequate=True):
            status='insufficient' if not adequate or pd.isna(value) else ('pass' if (value<=bound if op=='<=' else value>=bound) else 'fail')
            rows.append(dict(scenario=scenario,gate=name,value=value,criterion=op,bound=bound,status=status))
        check('false_reassurance_rate_all_high',v.false_reassurance_rate_all_high,g['max_false_reassurance_rate_all_high'],'<=',v.high_n>=g['min_high_n'])
        check('supported_high_alert_recall',v.supported_high_alert_recall,g['min_supported_high_alert_recall'],'>=',v.supported_high_n>=g['min_supported_high_n'])
        check('low_risk_fraction',v.low_risk_fraction,g['min_low_risk_fraction'],'>=')
        check('nonabstain_fraction',v.nonabstain_fraction,g['min_nonabstain_fraction'],'>=')
        check('minimum_facility_nonabstain_fraction',sites.nonabstain_fraction.min(),g['min_facility_nonabstain_fraction'],'>=')
        check('point_feature_supported_interval_coverage',point.supported_coverage,g['min_nonabstain_interval_coverage'],'>=')
    return pd.DataFrame(rows)

def load_holdout(root):
    receipts=acquire(root);frames=[];filters=[]
    for src in receipts:
        if not src['available']:filters.append(dict(state=src['state'],year=src['year'],stage='source_absent',n=0));continue
        raw=pd.read_csv(Path(root)/'data/external'/src['file'],dtype={'Facility ID':str,'Unit ID':str},low_memory=False)
        a,c=eligible(raw,src['year'],src['state']);a['state']=src['state'];frames.append(a)
        filters.extend(dict(state=src['state'],**row) for row in c)
    if not frames:raise ValueError('No available selected states')
    d=pd.concat(frames,ignore_index=True)
    return d,pd.DataFrame(filters),receipts

def run(root=ROOT,output=None,development_only=False):
    root=Path(root);reg,digest=read_protocol(root);out=Path(output or root/'results/v0.7-rare-event');out.mkdir(parents=True,exist_ok=True)
    de,df=load_external(root);de['state']='DE';df['state']='DE'
    me,mf,mr=load_states(root);ct,cf,cr=load_new(root,v05_protocol(root)[0]);old=pd.concat([me,ct],ignore_index=True)
    tr,dc,fit,rc,tc,reuse=split_prior(de,old);p90=float(tr.actual.quantile(.9));_,factor=rare_weights(fit,p90)
    # Fit and calibrate every model BEFORE loading the new-state files.
    support=PooledSupport().fit(fit,tc)
    points={};rads=[];riskmodels={};riskrecords=[];cutrecords=[];edges=[]
    for n in MODELS:
        m=TransferModel().fit(tr,'partial_pool_ridge') if n=='de_reference' else Point().fit(fit,n,p90)
        pc=m.predict(tc.drop(columns='actual'));sym,rad,rec=point_radii(tc,pc,p90)
        points[n]=(m,sym,rad);rads.extend(dict(model=n,**x) for x in rec)
    for n in CLASSIFIERS:
        m=Risk().fit(fit,n,p90);sfit=m.predict(fit.drop(columns='actual'));src=m.predict(rc.drop(columns='actual'));stc=m.predict(tc.drop(columns='actual'))
        rh=RiskHierarchy().fit(sfit,rc,src,p90);pooled,low,rec=warning_cuts(tc,stc,p90)
        riskmodels[n]=(m,rh,pooled,low);riskrecords.extend(dict(classifier=n,**r) for r in rh.records);cutrecords.extend(dict(classifier=n,**r) for r in rec);edges.extend(dict(classifier=n,index=i,edge=float(e)) for i,e in enumerate(rh.edges))
    # Persist independent calibration evidence, including model predictions and scores.
    cal=[]
    for role,d in [('risk',rc),('threshold',tc)]:
        s,dist,lim=support.predict(d)
        for n,(m,rh,cut,low) in riskmodels.items():
            a=d[KEY].copy();a['facility']=site_ids(d);a['role']=role;a['classifier']=n;a['p90']=p90;a['score']=m.predict(d.drop(columns='actual'));a['risk']=rh.predict(d,a.score.to_numpy());a['feature_supported']=s;a['support_score']=dist;a['support_threshold']=lim;cal.append(a)
    for n,(m,_,_) in points.items():
        a=tc[KEY].copy();a['facility']=site_ids(tc);a['model']=n;a['predicted']=m.predict(tc.drop(columns='actual'));a['p90']=p90
        a.to_csv(out/('residual_cal_'+n+'.csv'),index=False)
    if development_only:new=old.iloc[:0];nf=pd.DataFrame();nr=[]
    else:new,nf,nr=load_holdout(root)
    hold=new[(new.date>=TEST_START)&(new.date<END)]
    if not development_only and not len(hold):raise ValueError('No eligible new-state test records; no replacement')
    prior_sites=set(site_ids(pd.concat([fit,rc,tc])))
    if len(hold) and (set(hold.state)-set(NEW_STATES) or set(site_ids(hold))&prior_sites):raise ValueError('Holdout leakage')
    specs=[('reused_prior_states',reuse)]+([('untouched_new_states',hold)] if len(hold) else [])
    pp=[];ww=[];rr=[]
    for sc,d in specs:
        supported,dist,lim=support.predict(d)
        for n,(m,sym,rad) in points.items():
            p=m.predict(d.drop(columns='actual'));t=np.array([rad[x] for x in d.unit_type])
            cap=m.cap
            for method,(down,up) in zip(INTERVALS,[sym,(t[:,0],t[:,1])]):
                b=d[KEY].copy();b['facility']=site_ids(d);b['scenario']=sc;b['model']=n;b['interval']=method;b['predicted']=p;b['point_cap']=cap;b['p90']=p90;b['lower']=np.maximum(0,p-down);b['upper']=p+up;b['feature_supported']=supported;pp.append(b)
        for n,(m,rh,pooled,low) in riskmodels.items():
            score=m.predict(d.drop(columns='actual'));risk=rh.predict(d,score)
            b=d[KEY].copy();b['facility']=site_ids(d);b['scenario']=sc;b['classifier']=n;b['score']=score;b['risk']=risk;b['p90']=p90;b['feature_supported']=supported;b['support_score']=dist;b['support_threshold']=lim;b['bin']=rh.bin(score);b['global_cal_bin_n']=[rh.global_n[int(k)] for k in b.bin];b['type_cal_bin_n']=[rh.type_n.get((t,int(k)),0) for t,k in zip(d.unit_type,b.bin)];rr.append(b)
            for pol in (('row_pooled',) if n=='row_logit' else ('tail_pooled','tail_hierarchical')):
                dec,lowcut=decisions(d,score,supported,pooled,low,pol=='tail_hierarchical')
                a=b.drop(columns=['classifier','bin']).copy();a['policy']=pol;a['alert_cut']=pooled;a['low_cut']=lowcut;a['decision']=dec;ww.append(a)
    p=pd.concat(pp,ignore_index=True);w=pd.concat(ww,ignore_index=True);r=pd.concat(rr,ignore_index=True);cal=pd.concat(cal,ignore_index=True)
    pm=point_metrics(p);wm=warning_metrics(w);rm=risk_metrics(r);g=gates(wm,pm,reg)
    reliability=r.assign(high=(r.actual>=r.p90).astype(int)).groupby(['scenario','classifier','unit_type','bin'],sort=True).agg(n=('high','size'),high_n=('high','sum'),mean_risk=('risk','mean'),observed_rate=('high','mean'),global_cal_bin_n=('global_cal_bin_n','first'),type_cal_bin_n=('type_cal_bin_n','first')).reset_index()
    for name,obj in [('points',p),('warnings',w),('risks',r),('calibration_scores',cal),('point_metrics',pm),('warning_metrics',wm),('risk_metrics',rm),('reliability',reliability),('gates',g),('risk_bins',pd.DataFrame(riskrecords)),('score_edges',pd.DataFrame(edges)),('warning_cuts',pd.DataFrame(cutrecords)),('interval_radii',pd.DataFrame(rads)),('support_cuts',pd.DataFrame(support.records)),('filter_counts',pd.concat([df,mf,cf,nf],ignore_index=True))]:obj.to_csv(out/(name+'.csv'),index=False)
    splits=[]
    for role,z in [('fit',fit),('risk_cal',rc),('threshold_cal',tc),('reused_test',reuse),('new_test',hold)]:
        for (state,typ),s in z.groupby(['state','unit_type']):
            splits.append(dict(role=role,state=state,unit_type=typ,n=len(s),high_n=int((s.actual>=p90).sum()),facilities=s.facility.nunique(),first=str(s.date.min().date()),last=str(s.date.max().date())))
    pd.DataFrame(splits).to_csv(out/'splits.csv',index=False)
    receipt=dict(de=json.loads((root/'data/external/source_receipt.json').read_text()),me_nh=mr,ct_ri=cr,ma_vt=nr)
    (out/'source_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    manifest=dict(protocol=reg['protocol'],protocol_sha256=digest,development_only=development_only,p90=p90,training_rows=len(fit),training_high=int((fit.actual>=p90).sum()),risk_cal_rows=len(rc),threshold_cal_rows=len(tc),reused_rows=len(reuse),new_source_eligible_rows={s:int((new.state==s).sum()) for s in NEW_STATES},new_test_rows={s:int((hold.state==s).sum()) for s in NEW_STATES},new_test_facilities=len(set(site_ids(hold))),points_rows=len(p),warnings_rows=len(w),risks_rows=len(r),rare_factor=float(factor),calibration_rows=len(cal))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(pm.query("group=='all' and interval=='pooled_symmetric90'").to_string(index=False));print(wm.query("group=='all'").to_string(index=False));print(rm.query("group=='all'").to_string(index=False));print(g.to_string(index=False))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--output');a.add_argument('--development-only',action='store_true');args=a.parse_args();run(output=args.output,development_only=args.development_only)
