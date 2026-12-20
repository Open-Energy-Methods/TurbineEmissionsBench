"""Independent EPA reported NOx-rate challenge; no UCI concentration transfer."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from study import ROOT,sha,model,score
from uncertainty import abs_quantile
from acquire_external import acquire

LEARNERS=('mean','ridge','hist_gradient_boosting')
VARIANTS=(('mean','raw'),('ridge','raw'),('ridge','positive_log'),('hist_gradient_boosting','raw'),('hist_gradient_boosting','positive_log'))
FEATURES=('log_load_mw','log_heat_input_mmbtu','log_heat_rate_mmbtu_mwh','combined_cycle_reported')
LABEL='NOx Rate (lbs/mmBtu)'
CUT=pd.Timestamp('2023-10-01')
SCALE=.01
MIN_CAL=100
REQUIRED=['State','Facility ID','Facility Name','Unit ID','Associated Stacks','Date','Hour','Operating Time','Gross Load (MW)','Heat Input (mmBtu)','Heat Input Measure Indicator','NOx Rate (lbs/mmBtu)','NOx Rate Measure Indicator','Primary Fuel Type','Secondary Fuel Type','Unit Type']

def eligible(raw,year,state='DE'):
    if not set(REQUIRED)<=set(raw):raise ValueError('Unrecognized EPA schema')
    d=raw[REQUIRED].copy()
    if not (d.State==state).all():raise ValueError('State mismatch')
    d['date']=pd.to_datetime(d.Date,format='%Y-%m-%d',errors='raise')
    if not (d.date.dt.year==year).all() or not d.Hour.between(0,23).all() or not np.equal(d.Hour,d.Hour.astype(int)).all():raise ValueError('Year/hour mismatch')
    # Preserve IDs as strings, including published ** prefixes.
    if d[['Facility ID','Unit ID']].isna().any().any() or d.duplicated(['Facility ID','Unit ID','date','Hour']).any():raise ValueError('Invalid source keys')
    counts=[dict(year=year,stage='all_source_rows',n=len(d))]
    filters=[
        ('primary_pipeline_natural_gas',d['Primary Fuel Type']=='Pipeline Natural Gas'),
        ('reported_turbine_or_combined_cycle',d['Unit Type'].isin(['Combustion turbine','Combined cycle'])),
        ('full_hour',d['Operating Time']==1.),
        ('explicit_measured_NOx_rate',d['NOx Rate Measure Indicator']=='Measured'),
        ('explicit_measured_heat_input',d['Heat Input Measure Indicator']=='Measured'),
        ('no_reported_associated_stack',d['Associated Stacks'].isna() | (d['Associated Stacks']==''))
    ]
    numeric=['Gross Load (MW)','Heat Input (mmBtu)',LABEL]
    for k in numeric:d[k]=pd.to_numeric(d[k],errors='raise')
    filters.append(('finite_positive_load_heat_nonnegative_rate',np.isfinite(d[numeric]).all(axis=1)&(d[numeric[0]]>0)&(d[numeric[1]]>0)&(d[numeric[2]]>=0)))
    keep=pd.Series(True,index=d.index)
    for name,mask in filters:
        keep &= mask
        counts.append(dict(year=year,stage=name,n=int(keep.sum())))
    a=d[keep].rename(columns={'Facility ID':'facility','Facility Name':'facility_name','Unit ID':'unit','Hour':'hour','Unit Type':'unit_type','Gross Load (MW)':'load','Heat Input (mmBtu)':'heat',LABEL:'actual','Secondary Fuel Type':'secondary_fuel'}).copy()
    a['year']=year
    return a[['year','facility','facility_name','unit','unit_type','date','hour','load','heat','actual','secondary_fuel']],counts

def load_external(root):
    root=Path(root);reg=json.loads((root/'data/benchmarks/v03_external_registry.json').read_text())
    acquire(root);frames=[];counts=[]
    for src in reg['sources']:
        f=root/'data/external'/src['file'];raw=pd.read_csv(f,dtype={'Facility ID':str,'Unit ID':str},low_memory=False)
        a,c=eligible(raw,src['year']);frames.append(a);counts.extend(c)
    return pd.concat(frames,ignore_index=True),pd.DataFrame(counts)

def xfeatures(d):
    if not np.isfinite(d[['load','heat']]).all().all() or (d[['load','heat']]<=0).any().any():raise ValueError('Invalid physical inputs')
    if not d.unit_type.isin(['Combustion turbine','Combined cycle']).all():raise ValueError('Unknown unit classification')
    return pd.DataFrame(dict(log_load_mw=np.log1p(d.load),log_heat_input_mmbtu=np.log1p(d.heat),log_heat_rate_mmbtu_mwh=np.log1p(d.heat/d.load),combined_cycle_reported=(d.unit_type=='Combined cycle').astype(float)),index=d.index).loc[:,FEATURES]

def split(d,scenario,facility=None):
    if scenario not in ('temporal','unseen_facility'):raise ValueError('Unknown scenario')
    tr=d[(d.year==2023)&(d.date<CUT)];c=d[(d.year==2023)&(d.date>=CUT)];te=d[d.year==2024]
    if scenario=='unseen_facility':
        if facility is None:raise ValueError('Facility required')
        tr=tr[tr.facility!=facility];c=c[c.facility!=facility];te=te[te.facility==facility]
    elif facility is not None:raise ValueError('Unexpected facility')
    if len(tr)<MIN_CAL or len(c)<MIN_CAL or not len(te):raise ValueError('Insufficient split rows')
    return tr,c,te

def fitted_predictions(tr,Xc,Xt,learner,variant):
    if (learner,variant) not in VARIANTS or tuple(Xc.columns)!=FEATURES or tuple(Xt.columns)!=FEATURES:raise ValueError('Feature-only inference')
    z=tr.actual if variant=='raw' else np.log1p(tr.actual/SCALE)
    fit=model(learner).fit(xfeatures(tr),z)
    def pred(X):
        q=fit.predict(X)
        if variant=='positive_log':q=SCALE*np.expm1(q)
        if not np.isfinite(q).all():raise ValueError('Nonfinite prediction')
        return np.maximum(q,0)
    return pred(Xc),pred(Xt)

def metrics(g):
    y=g.actual.to_numpy();p=g.predicted.to_numpy();lo=g.lower.to_numpy();hi=g.upper.to_numpy()
    e=p-y;inside=(y>=lo)&(y<=hi);width=hi-lo
    return dict(n=len(g),rmse=float(np.sqrt(np.mean(e**2))),mae=float(np.mean(abs(e))),bias=float(np.mean(e)),coverage=float(inside.mean()),mean_width=float(width.mean()),interval_score=float(np.mean(width+20*(np.maximum(lo-y,0)+np.maximum(y-hi,0)))))

def summarize(p):
    rows=[]
    for k,g in p.groupby(['scenario','model','variant'],sort=True):
        info=dict(zip(['scenario','model','variant'],k))
        rows.append(dict(**info,group='all',group_value='all',**metrics(g)))
        for field in ('facility','unit_type','outside_train'):
            for v,s in g.groupby(field,sort=True):rows.append(dict(**info,group=field,group_value=str(v),**metrics(s)))
    return pd.DataFrame(rows)

def run(root=ROOT,output=None):
    root=Path(root);out=Path(output) if output else root/'results/v0.3-external';out.mkdir(parents=True,exist_ok=True)
    d,counts=load_external(root);pred=[];cal=[];fold=[]
    for scenario,f in [('temporal',None)]+[('unseen_facility',f) for f in sorted(d.loc[d.year==2024,'facility'].unique())]:
        tr,c,te=split(d,scenario,f);fold_id='all' if f is None else f
        Xtr=xfeatures(tr);Xc=xfeatures(c);Xt=xfeatures(te)
        flag=(Xt.lt(Xtr.min())|Xt.gt(Xtr.max())).any(axis=1).to_numpy()
        fold.append(dict(scenario=scenario,fold=fold_id,train_n=len(tr),calibration_n=len(c),test_n=len(te),train_facilities=';'.join(sorted(tr.facility.unique())),calibration_facilities=';'.join(sorted(c.facility.unique())),test_facilities=';'.join(sorted(te.facility.unique())),train_last_date=str(tr.date.max().date()),calibration_first_date=str(c.date.min().date()),calibration_last_date=str(c.date.max().date())))
        for l,v in VARIANTS:
            pc,pt=fitted_predictions(tr,Xc,Xt,l,v);q=abs_quantile(abs(c.actual.to_numpy()-pc),.9)
            basecols=['year','facility','unit','unit_type','date','hour','actual']
            a=te[basecols].copy();a['scenario']=scenario;a['fold']=fold_id;a['model']=l;a['variant']=v;a['predicted']=pt;a['radius']=q;a['lower']=np.maximum(0,pt-q);a['upper']=pt+q;a['outside_train']=flag;pred.append(a)
            cc=c[basecols].copy();cc['scenario']=scenario;cc['fold']=fold_id;cc['model']=l;cc['variant']=v;cc['predicted']=pc;cal.append(cc)
    p=pd.concat(pred,ignore_index=True);c=pd.concat(cal,ignore_index=True)
    p.to_csv(out/'predictions.csv',index=False);c.to_csv(out/'calibration_predictions.csv',index=False)
    counts.to_csv(out/'filter_counts.csv',index=False);pd.DataFrame(fold).to_csv(out/'folds.csv',index=False)
    d.groupby(['year','facility','facility_name','unit','unit_type']).size().rename('rows').reset_index().to_csv(out/'unit_coverage.csv',index=False)
    summarize(p).to_csv(out/'metrics.csv',index=False)
    (out/'source_receipt.json').write_bytes((root/'data/external/source_receipt.json').read_bytes())
    print(summarize(p).query("group=='all'").to_string(index=False))
if __name__=='__main__':run()
