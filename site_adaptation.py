"""Fixed v0.6 chronological adaptation diagnostic on previously examined states."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from study import ROOT,sha
from external_benchmark import load_external,split,xfeatures
from transfer import load_states,TransferModel,site_ids,TypeKNN,thresholds
from tail_transfer import load_new,protocol as v05_protocol,order_stat,intervals,classifier
BUDGETS=(7,30,90)
MODELS=('site_mean','offset','affine')
POLICIES=('site_sym_global_support','site_sym_local_support','site_tail_local_support')
MIN_ADAPT=100
MIN_CAL=100
MIN_HIGH=30
L2=500.
SCALE=.03
START=pd.Timestamp('2024-01-01')
CAL=pd.Timestamp('2024-04-01')
TEST=pd.Timestamp('2024-07-01')
END=pd.Timestamp('2025-01-01')
KEY=['state','facility','unit','unit_type','date','hour','actual','global_prediction']
def read_protocol(root):
    p=Path(root)/'data/benchmarks/v06_site_adaptation_protocol.json';r=json.loads(p.read_text())
    if (r['protocol']!='TEB-v0.6-site-adaptation-v1' or r['adaptation_calendar_days']!=list(BUDGETS) or r['point_models']!=['global',*MODELS] or r['warning_policies']!=list(POLICIES) or r['minimum_adaptation_rows']!=MIN_ADAPT or r['minimum_calibration_rows']!=MIN_CAL or r['minimum_high_calibration_rows']!=MIN_HIGH or r['ridge_penalty']!=L2 or r['affine_scale']!=SCALE):raise ValueError('Frozen protocol mismatch')
    return r,sha(p.read_bytes())
def windows(d,budget):
    if budget not in BUDGETS:raise ValueError('Unknown budget')
    a=d[(d.date>=START)&(d.date<min(START+pd.Timedelta(days=budget),CAL))]
    c=d[(d.date>=CAL)&(d.date<TEST)];t=d[(d.date>=TEST)&(d.date<END)]
    return a,c,t

class Adapter:
    def fit(self,a,training_mean,global_cap,name):
        if name not in MODELS:raise ValueError(name)
        if len(a) and (a.date.min()<START or a.date.max()>=CAL):raise ValueError('Adaptation label leakage')
        self.name=name;self.n=len(a);self.adapted=len(a)>=MIN_ADAPT;self.cap=global_cap
        self.mean=training_mean;self.center=0.;self.coef=np.zeros(2)
        if not self.adapted:return self
        base=a.global_prediction.to_numpy(float);y=a.actual.to_numpy(float)
        self.cap=max(global_cap,1.25*float(y.max()))
        self.center=float(base.mean());res=y-base
        if name=='site_mean':self.mean=float((y.sum()+L2*training_mean)/(len(y)+L2))
        elif name=='offset':self.coef[0]=float(res.sum()/(len(y)+L2))
        else:
            D=np.column_stack([np.ones(len(y)),(base-self.center)/SCALE])
            self.coef=np.linalg.solve(D.T@D+L2*np.eye(2),D.T@res)
        return self
    def predict(self,d):
        p=d.global_prediction.to_numpy(float)
        if not self.adapted:return p.copy()
        if self.name=='site_mean':q=np.full(len(p),self.mean)
        else:q=p+self.coef[0]+self.coef[1]*(p-self.center)/SCALE
        return np.clip(q,0,self.cap)

class LocalSupport:
    def fit(self,a,c):
        if (len(a) and a.date.max()>=CAL) or (len(c) and (c.date.min()<CAL or c.date.max()>=TEST)):raise ValueError('Support leakage')
        self.refs={}
        if len(a)<MIN_ADAPT:return self
        for typ,s in a.groupby('unit_type'):
            z=c[c.unit_type==typ]
            if len(s)<20 or len(z)<MIN_CAL:continue
            X=xfeatures(s).iloc[:,:3].to_numpy();C=xfeatures(z).iloc[:,:3].to_numpy()
            med=np.median(X,axis=0);q=np.quantile(X,[.25,.75],axis=0);scale=np.maximum(q[1]-q[0],1e-6)
            nn=NearestNeighbors(n_neighbors=20,n_jobs=1,algorithm='kd_tree').fit((X-med)/scale)
            cs=nn.kneighbors((C-med)/scale,return_distance=True)[0][:,-1]
            cut=float(np.quantile(cs,.9,method='higher'));self.refs[typ]=(med,scale,nn,cut)
        return self
    def predict(self,d):
        ok=np.zeros(len(d),bool);score=np.full(len(d),np.inf);cut=np.full(len(d),np.nan)
        for typ,(med,scale,nn,lim) in self.refs.items():
            mask=(d.unit_type==typ).to_numpy()
            if mask.any():
                X=xfeatures(d.loc[mask]).iloc[:,:3].to_numpy()
                z=nn.kneighbors((X-med)/scale,return_distance=True)[0][:,-1];score[mask]=z;cut[mask]=lim;ok[mask]=z<=lim
        return ok,score,cut

def local_radii(y,p,p90):
    y=np.asarray(y,dtype=float);p=np.asarray(p,dtype=float);h=y>=p90;e=y-p
    if len(y)<MIN_CAL:return None,None,int(h.sum())
    q=order_stat(abs(e),.10);sym=(q,q)
    if h.sum()<MIN_HIGH:return sym,None,int(h.sum())
    dn=max(0.,order_stat(-e,.05));up=max(0.,order_stat(e,.05),order_stat(e[h],.05))
    return sym,(dn,up),int(h.sum())

def warning_frame(t,budget,policy,p,radii,supported,p90,cal_n,high_n,adapt_n,extra_alarm=None):
    a=t[KEY].copy();a['budget']=budget;a['policy']=policy;a['predicted']=p;a['train_p90']=p90
    if radii is None:lo=np.full(len(t),np.nan);hi=lo.copy();supported=np.zeros(len(t),bool)
    else:
        dn,up=radii;lo=np.maximum(0,p-dn);hi=p+up
    al=hi>=p90
    if extra_alarm is not None:al|=extra_alarm
    a['lower']=lo;a['upper']=hi;a['supported']=supported
    a['decision']=np.where(~supported,'abstain',np.where(al,'alert','low_risk'))
    a['adapt_n']=adapt_n;a['cal_n']=cal_n;a['cal_high_n']=high_n
    return a

def groups(d):
    yield 'all','all',d
    for field in ('state','facility'):
        for value,s in d.groupby(field,sort=True):yield field,value,s

def summarize_points(p,p90):
    rows=[]
    for (budget,name),g in p.groupby(['budget','model'],sort=True):
        for field,value,z in groups(g):
            e=z.predicted-z.actual;h=z.actual>=p90
            rows.append(dict(budget=budget,model=name,group=field,value=value,n=len(z),rmse=float(np.sqrt(np.mean(e**2))),mae=float(np.mean(abs(e))),bias=float(np.mean(e)),high_n=int(h.sum()),high_mae=float(np.mean(abs(e[h]))) if h.any() else np.nan,adapted_fraction=float(z.adapted.mean())))
    return pd.DataFrame(rows)

def summarize_warnings(p):
    rows=[]
    for (budget,policy),g in p.groupby(['budget','policy'],sort=True):
        for field,value,z in groups(g):
            h=z.actual>=z.train_p90;al=z.decision=='alert';low=z.decision=='low_risk';ac=z.decision!='abstain';finite=np.isfinite(z.lower)&np.isfinite(z.upper);inside=(z.actual>=z.lower)&(z.actual<=z.upper)
            def ratio(a,b):return float(a/b) if b else np.nan
            rows.append(dict(budget=budget,policy=policy,group=field,value=value,n=len(z),high_n=int(h.sum()),supported_high_n=int((h&ac).sum()),high_alert_n=int((h&al).sum()),false_reassurance_n=int((h&low).sum()),high_abstain_n=int((h&~ac).sum()),alert_n=int(al.sum()),low_risk_n=int(low.sum()),abstain_n=int((~ac).sum()),finite_interval_fraction=float(finite.mean()),false_reassurance_rate_all_high=ratio((h&low).sum(),h.sum()),supported_high_alert_recall=ratio((h&al).sum(),(h&ac).sum()),alert_precision=ratio((h&al).sum(),al.sum()),low_risk_fraction=float(low.mean()),nonabstain_fraction=float(ac.mean()),nonabstain_interval_coverage=ratio((ac&inside).sum(),ac.sum()),finite_interval_coverage=ratio((finite&inside).sum(),finite.sum()),mean_finite_width=float((z.upper-z.lower)[finite].mean()) if finite.any() else np.nan))
    return pd.DataFrame(rows)

def research_gates(m,g):
    v=m.query("budget==90 and policy=='site_tail_local_support' and group=='all'").iloc[0]
    sites=m.query("budget==90 and policy=='site_tail_local_support' and group=='facility'")
    checks=[]
    def f(name,value,lim,op,adequate=True):
        s='insufficient' if not adequate or pd.isna(value) else ('pass' if (value<=lim if op=='<=' else value>=lim) else 'fail')
        checks.append(dict(gate=name,value=value,criterion=op,bound=lim,status=s))
    f('false_reassurance_rate_all_high',v.false_reassurance_rate_all_high,g['max_false_reassurance_rate_all_high'],'<=',v.high_n>=g['min_high_n'])
    f('supported_high_alert_recall',v.supported_high_alert_recall,g['min_supported_high_alert_recall'],'>=',v.supported_high_n>=g['min_supported_high_n'])
    for k in ('low_risk_fraction','nonabstain_fraction','nonabstain_interval_coverage'):f(k,v[k],g['min_'+k],'>=')
    f('minimum_facility_nonabstain_fraction',sites.nonabstain_fraction.min(),g['min_facility_nonabstain_fraction'],'>=')
    return pd.DataFrame(checks)
def run(root=ROOT,output=None):
    root=Path(root);reg,digest=read_protocol(root);out=Path(output or root/'results/v0.6-adaptation');out.mkdir(parents=True,exist_ok=True)
    de,dc=load_external(root);de['state']='DE';tr,gc,_=split(de,'temporal')
    me,mc,mr=load_states(root);v5,_=v05_protocol(root);ct,cc,cr=load_new(root,v5)
    d=pd.concat([me,ct],ignore_index=True);d['facility']=site_ids(d)
    if set(d.state)!=set(reg['source_states']) or set(d.year)!={2024}:raise ValueError('Source mismatch')
    base=TransferModel().fit(tr,'partial_pool_ridge')
    d['global_prediction']=base.predict(d.drop(columns='actual'));gp=base.predict(gc.drop(columns='actual'))
    p90=float(tr.actual.quantile(.9));oog=TypeKNN().fit(tr);s,_=oog.score(gc);lim=thresholds(s)['knn90'];s,_=oog.score(d);d['global_supported']=np.isfinite(s)&(s<=lim)
    gl=intervals(gc.actual,gp,p90);risk,cut,_=classifier(tr,gc,p90);d['global_risk']=risk(d.drop(columns='actual'))
    pts=[];warn=[];fits=[];support_rows=[]
    def point(t,budget,name,model,p):
        z=t[KEY].copy();z['budget']=budget;z['model']=name;z['predicted']=p;z['adapted']=False if model is None else model.adapted;z['adapt_n']=0 if model is None else model.n;z['point_cap']=base.cap if model is None else model.cap;pts.append(z)
    for site,s in d.groupby('facility',sort=True):
        _,_,t=windows(s,90)
        if not len(t):continue
        p=t.global_prediction.to_numpy();point(t,0,'global',None,p)
        for kind in ('symmetric90','tail_guard'):
            warn.append(warning_frame(t,0,'global_'+kind,p,gl[kind],t.global_supported.to_numpy(),p90,len(gc),int((gc.actual>=p90).sum()),0,t.global_risk.to_numpy()>=cut if kind=='tail_guard' else None))
        for budget in BUDGETS:
            a,c,t=windows(s,budget)
            sup=LocalSupport().fit(a,c);local,sc,cutoff=sup.predict(t)
            q=t[['state','facility','unit','date','hour']].copy();q['budget']=budget;q['support_score']=sc;q['support_threshold']=cutoff;q['local_supported']=local;q['global_supported']=t.global_supported;support_rows.append(q)
            for name in MODELS:
                model=Adapter().fit(a,base.mean,base.cap,name);p=model.predict(t.drop(columns='actual'))
                point(t,budget,name,model,p)
                fits.append(dict(state=s.state.iloc[0],facility=site,budget=budget,model=name,adapt_n=len(a),adapt_first=str(a.date.min()),adapt_last=str(a.date.max()),cal_n=len(c),cal_first=str(c.date.min()),cal_last=str(c.date.max()),test_n=len(t),test_first=str(t.date.min()),test_last=str(t.date.max()),adapted=model.adapted,point_cap=model.cap,coef0=model.coef[0],coef1=model.coef[1],center=model.center,mean=model.mean))
                if name!='offset':continue
                sym,tail,nh=local_radii(c.actual,model.predict(c.drop(columns='actual')),p90)
                for pol,rad,support in [(POLICIES[0],sym,t.global_supported.to_numpy()),(POLICIES[1],sym,local),(POLICIES[2],tail,local)]:
                    warn.append(warning_frame(t,budget,pol,p,rad if model.adapted else None,support,p90,len(c),nh,len(a)))
    p=pd.concat(pts,ignore_index=True);w=pd.concat(warn,ignore_index=True);f=pd.DataFrame(fits);u=pd.concat(support_rows,ignore_index=True)
    pm=summarize_points(p,p90);wm=summarize_warnings(w);g=research_gates(wm,reg['gates'])
    for name,obj in [('points',p),('warnings',w),('fits',f),('support',u),('point_metrics',pm),('warning_metrics',wm),('gates',g)]:obj.to_csv(out/(name+'.csv'),index=False)
    manifest=dict(protocol=reg['protocol'],protocol_sha256=digest,source_rows=len(d),evaluation_rows=int((p.budget==0).sum()),evaluation_facilities=int(p.facility.nunique()),point_rows=len(p),warning_rows=len(w),support_rows=len(u),p90=p90,train_mean=base.mean,source_states=sorted(set(d.state)),source_receipt=dict(de=json.loads((root/'data/external/source_receipt.json').read_text()),me_nh=mr,ct_ri=cr))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(pm.query("group=='all'").to_string(index=False));print(wm.query("group=='all'").to_string(index=False));print(g.to_string(index=False))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--output');args=a.parse_args();run(output=args.output)
