"""Retrospective v0.8 alert-only high-domain rescue. No test label in policy."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from study import ROOT,sha
from external_benchmark import load_external,xfeatures
from transfer import load_states,site_ids
from tail_transfer import load_new,protocol as v05_protocol
from rare_event import load_holdout,split_prior,read_protocol as v07_protocol,TEST_START,END
POLICIES=('v07_reference','high_support90','high_support95','score_only_diagnostic')
FEATURES=('log_load_mw','log_heat_input_mmbtu','log_heat_rate_mmbtu_mwh')
KEY=['state','facility','unit','date','hour']
P90=.074
K=20
MIN_HIGH=30
def protocol(root):
    p=Path(root)/'data/benchmarks/v08_high_event_coverage_protocol.json';r=json.loads(p.read_text())
    if r['protocol']!='TEB-v0.8-high-event-coverage-v1' or r['primary']!='high_support90' or r['policies']!=list(POLICIES) or r['p90']!=P90:raise ValueError('Frozen protocol mismatch')
    return r,sha(p.read_bytes())
def file_hash(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify_reference(root,ref):
    root,ref=Path(root),Path(ref)
    receipt=json.loads((root/'results/evidence-v0.7/ci_verification.json').read_text())
    names=('warnings.csv','gates.csv','manifest.json','source_receipt.json','support_cuts.csv')
    for n in names:
        if file_hash(ref/n)!=receipt['result_artifact_members'][n]['sha256']:raise ValueError('Frozen reference member mismatch: '+n)
    return receipt
class HighSupport:
    """Feature-only high-domain inference. Fitted on labeled prior highs only."""
    def fit(self,fit,cal):
        if len(fit) and fit.date.max()>=pd.Timestamp('2024-04-01'):raise ValueError('Late fitting row')
        if len(cal) and (cal.date.min()<pd.Timestamp('2024-05-01') or cal.date.max()>=TEST_START):raise ValueError('Calibration leakage')
        self.refs={};self.cuts=[];self.envelopes=[];self.env={}
        for typ,s in fit.groupby('unit_type'):
            a=xfeatures(s).loc[:,FEATURES].to_numpy();h=s.actual.to_numpy()>=P90;high=a[h];c=cal[(cal.unit_type==typ)&(cal.actual>=P90)]
            lo,hi=np.quantile(a,[.01,.99],axis=0);hlo,hhi=(np.quantile(high,[.01,.99],axis=0) if len(high) else (np.full(3,np.nan),np.full(3,np.nan)))
            self.env[typ]=(lo,hi,hlo,hhi)
            for i,f in enumerate(FEATURES):self.envelopes.append(dict(unit_type=typ,feature=f,all_lo=lo[i],all_hi=hi[i],high_lo=hlo[i],high_hi=hhi[i],fit_n=len(a),fit_high_n=len(high)))
            rec=dict(unit_type=typ,fit_n=len(a),fit_high_n=len(high),cal_high_n=len(c),cut90=np.nan,cut95=np.nan,qualified=False)
            if len(high)>=K and len(c)>=MIN_HIGH:
                med=np.median(a,axis=0);q=np.quantile(a,[.25,.75],axis=0);scale=np.maximum(q[1]-q[0],1e-6)
                nn=NearestNeighbors(n_neighbors=K,n_jobs=1,algorithm='kd_tree').fit((high-med)/scale)
                C=xfeatures(c).loc[:,FEATURES].to_numpy();dist=nn.kneighbors((C-med)/scale,return_distance=True)[0][:,-1]
                c90,c95=np.quantile(dist,[.9,.95],method='higher')
                self.refs[typ]=(med,scale,nn,float(c90),float(c95));rec.update(cut90=float(c90),cut95=float(c95),qualified=True)
            self.cuts.append(rec)
        return self
    def predict(self,d):
        dist=np.full(len(d),np.inf);c90=np.full(len(d),np.nan);c95=c90.copy();outside=np.zeros((len(d),3),bool);hout=outside.copy()
        for typ,(lo,hi,hlo,hhi) in self.env.items():
            mask=(d.unit_type==typ).to_numpy()
            if not mask.any():continue
            X=xfeatures(d.loc[mask]).loc[:,FEATURES].to_numpy()
            outside[mask]=(X<lo)|(X>hi);hout[mask]=(X<hlo)|(X>hhi)
            if typ in self.refs:
                med,scale,nn,l90,l95=self.refs[typ];dist[mask]=nn.kneighbors((X-med)/scale,return_distance=True)[0][:,-1];c90[mask]=l90;c95[mask]=l95
        return dist,c90,c95,outside,hout
def promote(base,score,alert_cut,qualified,dist,cut,diagnostic=False):
    base=np.asarray(base);allowed=(base=='abstain')&qualified&(score>=alert_cut)
    if not diagnostic:allowed&=np.isfinite(dist)&np.isfinite(cut)&(dist<=cut)
    return np.where(allowed,'alert',base)
def ratio(a,b):return float(a/b) if b else np.nan
def summarize(d):
    rows=[]
    for sc,g in d.groupby('scenario',sort=True):
        groups=[('all','all',g)]
        for field in ('state','facility','unit_type'):
            groups.extend((field,k,z) for k,z in g.groupby(field,sort=True))
        for field,value,z in groups:
            h=z.actual>=P90;non=~h
            for policy in POLICIES:
                dec=z[policy];al=dec=='alert';low=dec=='low_risk';ret=al|low;resc=(z.v07_reference=='abstain')&al
                rows.append(dict(scenario=sc,policy=policy,group=field,value=value,n=len(z),high_n=int(h.sum()),alert_n=int(al.sum()),low_risk_n=int(low.sum()),abstain_n=int((~ret).sum()),high_alert_n=int((al&h).sum()),high_low_n=int((low&h).sum()),high_abstain_n=int((~ret&h).sum()),false_alert_n=int((al&non).sum()),rescued_n=int(resc.sum()),rescued_high_n=int((resc&h).sum()),rescued_false_n=int((resc&non).sum()),nonabstain_fraction=float(ret.mean()),low_risk_fraction=float(low.mean()),false_reassurance_rate_all_high=ratio((low&h).sum(),h.sum()),supported_high_n=int((ret&h).sum()),supported_high_alert_recall=ratio((al&h).sum(),(ret&h).sum()),high_retention=ratio((ret&h).sum(),h.sum()),all_high_alert_recall=ratio((al&h).sum(),h.sum()),alert_precision=ratio((al&h).sum(),al.sum()),false_alerts_per_1000_nonhigh=1000*ratio((al&non).sum(),non.sum())))
    return pd.DataFrame(rows)
def qualification(m,point,reg,old):
    rows=[]
    for (sc,pol),g in m.groupby(['scenario','policy']):
        v=g[g.group=='all'].iloc[0];sites=g[g.group=='facility']
        vg=old['gates'];ng=reg['new_gates'];cov=point[(point.scenario==sc)&(point.gate=='point_feature_supported_interval_coverage')].value.iloc[0]
        def check(name,val,op,lim,adequate=True):
            s='insufficient' if not adequate or pd.isna(val) else ('pass' if (val<=lim if op=='<=' else val>=lim) else 'fail')
            rows.append(dict(scenario=sc,policy=pol,gate=name,value=val,criterion=op,bound=lim,status=s,diagnostic_only=pol=='score_only_diagnostic'))
        check('false_reassurance_rate_all_high',v.false_reassurance_rate_all_high,'<=',vg['max_false_reassurance_rate_all_high'],v.high_n>=vg['min_high_n'])
        check('supported_high_alert_recall',v.supported_high_alert_recall,'>=',vg['min_supported_high_alert_recall'],v.supported_high_n>=vg['min_supported_high_n'])
        check('low_risk_fraction',v.low_risk_fraction,'>=',vg['min_low_risk_fraction'])
        check('nonabstain_fraction',v.nonabstain_fraction,'>=',vg['min_nonabstain_fraction'])
        check('minimum_facility_nonabstain_fraction',sites.nonabstain_fraction.min(),'>=',vg['min_facility_nonabstain_fraction'])
        check('point_feature_supported_interval_coverage',cov,'>=',vg['min_nonabstain_interval_coverage'])
        check('high_retention',v.high_retention,'>=',ng['min_high_retention'],v.high_n>=ng['min_high_n'])
        check('all_high_alert_recall',v.all_high_alert_recall,'>=',ng['min_all_high_alert_recall'],v.high_n>=ng['min_high_n'])
        check('alert_precision',v.alert_precision,'>=',ng['min_alert_precision'])
    return pd.DataFrame(rows)
def diagnostics(d):
    z=d.copy();z['label_class']=np.where(z.actual>=P90,'high','other')
    rows=[]
    for (sc,typ,h),s in z.groupby(['scenario','unit_type','label_class'],sort=True):
        for f in ('feature_supported','high_supported90','high_supported95','score_high','outside_any_marginal','outside_any_high_marginal','joint_ood_no_marginal',*['outside_'+f for f in FEATURES],*['outside_high_'+f for f in FEATURES]):
            rows.append(dict(scenario=sc,unit_type=typ,label_class=h,diagnostic=f,n=len(s),count=int(s[f].sum()),fraction=float(s[f].mean())))
    reasons=z.groupby(['scenario','unit_type','label_class','reason'],sort=True).size().rename('n').reset_index()
    return pd.DataFrame(rows),reasons
def run(root=ROOT,ref=None,out=None):
    root=Path(root);ref=Path(ref or root/'hosted-v07');out=Path(out or root/'results/v0.8-coverage');out.mkdir(parents=True,exist_ok=True)
    reg,digest=protocol(root);old,_=v07_protocol(root);rec=verify_reference(root,ref)
    de,_=load_external(root);de['state']='DE';me,_,mr=load_states(root);ct,_,cr=load_new(root,v05_protocol(root)[0]);prior=pd.concat([me,ct],ignore_index=True)
    _,_,fit,_,cal,reuse=split_prior(de,prior);hs=HighSupport().fit(fit,cal)
    new,_,nr=load_holdout(root);test=new[(new.date>=TEST_START)&(new.date<END)]
    source=dict(de=json.loads((root/'data/external/source_receipt.json').read_text()),me_nh=mr,ct_ri=cr,ma_vt=nr)
    if source!=json.loads((ref/'source_receipt.json').read_text()):raise ValueError('Source receipts differ from v0.7')
    source_df=pd.concat([reuse.assign(scenario='reused_prior_states'),test.assign(scenario='untouched_new_states')],ignore_index=True)
    source_df['facility']=site_ids(source_df);source_df['date']=source_df.date.dt.strftime('%Y-%m-%d')
    w=pd.read_csv(ref/'warnings.csv',dtype={'unit':str,'facility':str},float_precision='round_trip');w=w[w.policy=='tail_hierarchical'].drop(columns='policy')
    j=w.merge(source_df[KEY+['scenario','unit_type','actual','load','heat']],on=KEY+['scenario'],suffixes=('_ref','_source'),validate='one_to_one')
    if len(j)!=len(w) or len(j)!=len(source_df) or not np.array_equal(j.actual_ref,j.actual_source) or not np.array_equal(j.unit_type_ref,j.unit_type_source):raise ValueError('Reference/source key or label mismatch')
    j=j.rename(columns={'actual_ref':'actual','unit_type_ref':'unit_type','decision':'v07_reference'}).drop(columns=['actual_source','unit_type_source'])
    dist,c90,c95,o,ho=hs.predict(j.drop(columns='actual'));j['high_dist']=dist;j['high_cut90']=c90;j['high_cut95']=c95
    qual=np.isfinite(c90)&np.isfinite(j.low_cut.to_numpy());j['type_qualified']=qual
    j['high_supported90']=qual&np.isfinite(dist)&(dist<=c90);j['high_supported95']=qual&np.isfinite(dist)&(dist<=c95)
    j['score_high']=j.score>=j.alert_cut
    for i,f in enumerate(FEATURES):j['outside_'+f]=o[:,i];j['outside_high_'+f]=ho[:,i]
    j['outside_any_marginal']=o.any(axis=1);j['outside_any_high_marginal']=ho.any(axis=1);j['joint_ood_no_marginal']=~j.feature_supported&~j.outside_any_marginal
    j['reason']=np.select([j.v07_reference!='abstain',~qual,~j.score_high,~j.high_supported90],['reference_retained','type_unqualified','score_below_alert_cut','outside_high_domain'],default='eligible_high_domain_rescue')
    for pol,cut,diag in [('high_support90',c90,False),('high_support95',c95,False),('score_only_diagnostic',c90,True)]:
        j[pol]=promote(j.v07_reference,j.score.to_numpy(),j.alert_cut.to_numpy(),qual,dist,cut,diag)
    m=summarize(j);g=qualification(m,pd.read_csv(ref/'gates.csv'),reg,old);di,reasons=diagnostics(j)
    for name,obj in [('decisions',j),('metrics',m),('gates',g),('diagnostics',di),('reasons',reasons),('high_support_cuts',pd.DataFrame(hs.cuts)),('feature_envelopes',pd.DataFrame(hs.envelopes))]:obj.to_csv(out/(name+'.csv'),index=False)
    manifest=dict(protocol=reg['protocol'],protocol_sha256=digest,reference_artifact=reg['reference_artifact'],reference_members={k:rec['result_artifact_members'][k]['sha256'] for k in ('warnings.csv','gates.csv','manifest.json','source_receipt.json','support_cuts.csv')},test_rows=len(j),fit_rows=len(fit),cal_rows=len(cal),reused_rows=int((j.scenario=='reused_prior_states').sum()),ma_rows=int((j.scenario=='untouched_new_states').sum()),source_receipt=source)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(m.query("group=='all'").to_string(index=False));print(g.query("policy=='high_support90'").to_string(index=False))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--reference');a.add_argument('--output');args=a.parse_args();run(ref=args.reference,out=args.output)
