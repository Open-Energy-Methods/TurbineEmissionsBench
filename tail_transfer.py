"""Frozen v0.5 three-way warning study. All gates are research criteria."""
import argparse,hashlib,json,platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from study import ROOT,sha
from external_benchmark import eligible,load_external,split,xfeatures,metrics
from transfer import TransferModel,TypeKNN,thresholds,site_ids,load_states
from deterministic_tree import IntegerTree
from acquire_tail import acquire

MODELS=('mean','partial_pool_ridge','integer_tree')
METHODS=('symmetric90','asymmetric90','tail_guard')
MIN_HIGH=30
POLICY=('alert','low_risk','abstain')
def protocol(root):
    p=Path(root)/'data/benchmarks/v05_tail_protocol.json';r=json.loads(p.read_text())
    if (r['protocol']!='TEB-v0.5-tail-transfer-v1' or r['unseen_states']!=['CT','RI'] or r['point_models']!=list(MODELS) or r['intervals']!=list(METHODS) or r['min_calibration_high']!=MIN_HIGH or r['primary']!={'model':'integer_tree','interval':'tail_guard'}):raise ValueError('Frozen protocol mismatch')
    return r,sha(p.read_bytes())

def order_stat(x,alpha):
    x=np.sort(np.asarray(x,float))
    if not len(x) or not np.isfinite(x).all():raise ValueError('Invalid calibration residuals')
    k=int(np.ceil((len(x)+1)*(1-alpha)))
    return float(x[k-1]) if k<=len(x) else float('inf')

def classifier(tr,cal,t):
    y=(tr.actual>=t).astype(int);c=(cal.actual>=t).to_numpy()
    if y.nunique()!=2 or c.sum()<MIN_HIGH:raise ValueError('Insufficient historical high labels')
    m=make_pipeline(StandardScaler(),LogisticRegression(C=1.,class_weight='balanced',solver='lbfgs',max_iter=1000)).fit(xfeatures(tr),y)
    def score(d):return np.round(m.predict_proba(xfeatures(d))[:,1],8)
    cp=score(cal)
    # Largest observed score with >=95% recall in historical calibration.
    vals=np.sort(cp[c]);allowed=int(np.floor(.05*len(vals)));threshold=float(vals[allowed])
    return score,threshold,float((cp[c]>=threshold).mean())

def intervals(y,p,threshold):
    y=np.asarray(y);p=np.asarray(p);e=y-p
    q=order_stat(abs(e),.10)
    down=max(0.,order_stat(-e,.05));up=max(0.,order_stat(e,.05))
    high=y>=threshold
    if high.sum()<MIN_HIGH:raise ValueError('Insufficient historical high observations')
    hu=max(up,order_stat(e[high],.05),0.)
    return {'symmetric90':(q,q),'asymmetric90':(down,up),'tail_guard':(down,hu)}

def decision(upper,score,threshold,p90,accept,method):
    alarm=(upper>=p90)
    if method=='tail_guard':alarm|=score>=threshold
    return np.where(~accept,'abstain',np.where(alarm,'alert','low_risk'))

def region_metrics(z):
    y=z.actual.to_numpy();p90=z.train_p90.to_numpy();high=y>=p90;dec=z.decision.to_numpy()
    supported=dec!='abstain';low=dec=='low_risk';alert=dec=='alert'
    hi=z.upper.to_numpy();lo=z.lower.to_numpy();inside=(y>=lo)&(y<=hi)
    def frac(num,den):return float(num/den) if den else None
    h=int(high.sum());sh=int((high&supported).sum());tp=int((high&alert).sum());fr=int((high&low).sum());ns=int(supported.sum())
    r=metrics(z)
    r.update(high_n=h,supported_high_n=sh,alert_n=int(alert.sum()),low_risk_n=int(low.sum()),abstain_n=int((~supported).sum()),false_reassurance_n=fr,interval_false_reassurance_n=int((high&(hi<p90)).sum()),high_abstain_n=int((high&~supported).sum()),false_reassurance_rate_all_high=frac(fr,h),supported_high_alert_recall=frac(tp,sh),alert_precision=frac(tp,int(alert.sum())),low_risk_fraction=float(low.mean()),nonabstain_fraction=float(supported.mean()),nonabstain_interval_coverage=frac(int((inside&supported).sum()),ns),upper_miss_rate=float((y>hi).mean()),lower_miss_rate=float((y<lo).mean()),high_upper_miss_rate=frac(int((high&(y>hi)).sum()),h))
    return r

def aggregate(p):
    rows=[]
    for (scenario,name,method),g in p.groupby(['scenario','model','interval'],sort=True):
        for field in ('all','state','facility'):
            gs=[('all',g)] if field=='all' else g.groupby(field,sort=True)
            for label,z in gs:rows.append(dict(scenario=scenario,model=name,interval=method,group=field,value=label,**region_metrics(z)))
    return pd.DataFrame(rows)

def assess(z,gates):
    z=z[(z.model=='integer_tree')&(z.interval=='tail_guard')];rows=[]
    for scenario,g in z.groupby('scenario'):
        v=g[g.group=='all'].iloc[0];sites=g[g.group=='facility']
        def check(name,value,bound,op,adequate=True):
            status='insufficient' if not adequate or value is None or pd.isna(value) else ('pass' if (value<=bound if op=='<=' else value>=bound) else 'fail')
            rows.append(dict(scenario=scenario,gate=name,value=value,criterion=op,bound=bound,status=status))
        check('false_reassurance_rate_all_high',v.false_reassurance_rate_all_high,gates['max_false_reassurance_rate_all_high'],'<=',v.high_n>=gates['min_high_n'])
        check('supported_high_alert_recall',v.supported_high_alert_recall,gates['min_supported_high_alert_recall'],'>=',v.supported_high_n>=gates['min_supported_high_n'])
        for key in ('low_risk_fraction','nonabstain_fraction','nonabstain_interval_coverage'):
            check(key,v[key],gates['min_'+key],'>=')
        check('minimum_facility_nonabstain_fraction',sites.nonabstain_fraction.min(),gates['min_facility_nonabstain_fraction'],'>=')
    return pd.DataFrame(rows)

def load_new(root,r):
    receipts=acquire(root);frames=[];filters=[]
    for src in receipts:
        raw=pd.read_csv(Path(root)/'data/external'/src['file'],dtype={'Facility ID':str,'Unit ID':str},low_memory=False)
        a,c=eligible(raw,src['year'],src['state']);a['state']=src['state'];frames.append(a)
        filters.extend(dict(state=src['state'],**row) for row in c)
    d=pd.concat(frames,ignore_index=True)
    if not len(d):raise ValueError('No eligible holdout rows; do not replace states')
    return d,pd.DataFrame(filters),receipts

def run(root=ROOT,output=None,development_only=False):
    root=Path(root);reg,digest=protocol(root);out=Path(output or root/'results/v0.5-tail');out.mkdir(parents=True,exist_ok=True)
    de,dc=load_external(root);de['state']='DE';dc['state']='DE'
    reuse,rc,rr=load_states(root)
    if development_only:new=de.iloc[:0];nc=pd.DataFrame();nr=[]
    else:new,nc,nr=load_new(root,reg)
    counts=pd.concat([dc,rc,nc],ignore_index=True)
    folds=[];preds=[];cals=[];fit_checks=[]
    specs=[]
    for f in [None]+sorted(de[de.year==2024].facility.unique()):
        tr,ca,te=split(de,'temporal' if f is None else 'unseen_facility',f)
        specs.append(('de_temporal' if f is None else 'de_unseen_facility','all' if f is None else 'DE:'+f,tr,ca,te))
    tr,ca,_=split(de,'temporal');specs.append(('reused_me_nh','ME_NH',tr,ca,reuse))
    if len(new):specs.append(('new_ct_ri','CT_RI',tr,ca,new))
    for scenario,fold,tr,ca,te in specs:
        if set(tr.state)!={'DE'} or set(ca.state)!={'DE'} or tr.date.max()>=ca.date.min() or ca.date.max()>=te.date.min():raise ValueError('Split leakage')
        if scenario!='de_temporal' and (set(site_ids(tr))|set(site_ids(ca)))&set(site_ids(te)):raise ValueError('Facility leakage')
        p90=float(tr.actual.quantile(.9));score,cut,cal_recall=classifier(tr,ca,p90)
        ood=TypeKNN().fit(tr);cs,_=ood.score(ca);ts,_=ood.score(te);ood_cut=float(thresholds(cs)['knn90']);accept=np.isfinite(ts)&(ts<=ood_cut)
        cc=score(ca.drop(columns='actual'));tc=score(te.drop(columns='actual'))
        folds.append(dict(scenario=scenario,fold=fold,train_n=len(tr),calibration_n=len(ca),test_n=len(te),train_sites=';'.join(sorted(set(site_ids(tr)))),cal_sites=';'.join(sorted(set(site_ids(ca)))),test_sites=';'.join(sorted(set(site_ids(te)))),train_last=str(tr.date.max().date()),cal_first=str(ca.date.min().date()),cal_last=str(ca.date.max().date()),test_first=str(te.date.min().date()),p90=p90,cal_high_n=int((ca.actual>=p90).sum()),classifier_threshold=cut,cal_high_recall=cal_recall,ood_threshold=ood_cut))
        for name in MODELS:
            if name=='integer_tree':
                model=IntegerTree().fit(tr)
                rev=IntegerTree().fit(tr.iloc[::-1])
                # By design, integer tree invariance to source row permutation.
                ticks=model.predict_ticks(te.drop(columns='actual'));assert np.array_equal(ticks,rev.predict_ticks(te.drop(columns='actual')))
                assert model.trees==rev.trees
                fit_checks.append(dict(scenario=scenario,fold=fold,n=len(ticks),row_order_exact=True,tree_exact=True,ticks_sha256=hashlib.sha256(ticks.astype('<i8').tobytes()).hexdigest()))
            else:model=TransferModel().fit(tr,name)
            pc=model.predict(ca.drop(columns='actual'));pt=model.predict(te.drop(columns='actual'))
            if not np.isfinite(pt).all() or (pt<0).any():raise ValueError('Invalid point prediction')
            radii=intervals(ca.actual,pc,p90)
            if not all(np.isfinite(v).all() for v in radii.values()):raise ValueError('Insufficient finite interval calibration')
            keys=['state','year','facility','unit','unit_type','date','hour','actual']
            b=ca[keys].copy();b['facility']=site_ids(ca);b['scenario']=scenario;b['fold']=fold;b['model']=name;b['predicted']=pc;b['train_p90']=p90;b['risk_score']=cc;b['ood_score']=cs;cals.append(b)
            for method,(down,up) in radii.items():
                a=te[keys].copy();a['facility']=site_ids(te);a['scenario']=scenario;a['fold']=fold;a['model']=name;a['interval']=method;a['predicted']=pt;a['lower']=np.maximum(0,pt-down);a['upper']=pt+up;a['train_p90']=p90;a['risk_score']=tc;a['risk_threshold']=cut;a['ood_score']=ts;a['ood_threshold']=ood_cut;a['supported']=accept;a['decision']=decision(a.upper.to_numpy(),tc,cut,p90,accept,method);a['down_radius']=down;a['up_radius']=up
                preds.append(a)
    p=pd.concat(preds,ignore_index=True);c=pd.concat(cals,ignore_index=True);z=aggregate(p);g=assess(z,reg['gates'])
    p.to_csv(out/'predictions.csv',index=False);c.to_csv(out/'calibration_predictions.csv',index=False);z.to_csv(out/'metrics.csv',index=False);g.to_csv(out/'gates.csv',index=False)
    pd.DataFrame(folds).to_csv(out/'folds.csv',index=False);pd.DataFrame(fit_checks).to_csv(out/'exact_tree_checks.csv',index=False);counts.to_csv(out/'filter_counts.csv',index=False)
    (out/'source_receipt.json').write_text(json.dumps(dict(de=json.loads((root/'data/external/source_receipt.json').read_text()),me_nh=rr,ct_ri=nr),indent=2)+'\n')
    (out/'manifest.json').write_text(json.dumps(dict(protocol=reg['protocol'],protocol_sha256=digest,development_only=development_only,python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__,new_state_rows=len(new),new_state_facilities=len(set(site_ids(new))),prediction_rows=len(p),calibration_rows=len(c),state_counts=new.groupby('state').size().to_dict()),indent=2)+'\n')
    print(z.query("group=='all' and interval=='tail_guard'").to_string(index=False))
    print(g.to_string(index=False))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--development-only',action='store_true');a.add_argument('--output');args=a.parse_args();run(output=args.output,development_only=args.development_only)
