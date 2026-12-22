"""Bounded tensor-interpolated conditional NOx surrogate with explicit synthetic uncertainty."""
from __future__ import annotations
import argparse,itertools,json,math
from numbers import Real
from pathlib import Path
import numpy as np
import pandas as pd
from generate_v10 import ROOT,P,KEYS,protocol
from physical_bridge import digest

METHODS=('linear_rate','log_rate','physics_inventory_log')
PRIMARY=METHODS[-1]
def read(path):return pd.read_csv(path,float_precision='round_trip')
def finite_number(x):return isinstance(x,Real) and not isinstance(x,bool) and math.isfinite(x)

def fuel_factor(h,phi,c):
    """lb/MMBtu HHV per mol NO+NO2/kg primary products; explicit stoichiometry."""
    x=h/100;mf=(1-x)*c['CH4']+x*c['H2']
    z=x*c['H2']/mf
    hhv=(1-z)*c['CH4_HHV']+z*c['H2_HHV']
    air=(2*(1-x)+.5*x)/phi*(c['O2']+.79/.21*c['N2'])
    yf=mf/(mf+air)
    return c['NO2_kg_mol']*c['J_MMBtu']/(c['kg_lb']*yf*hhv)

def transformed(k,x):
    if k in ('p_bar','quench_ms'):return np.log(x)
    if k=='specific_UA_W_per_kg_K':return np.log1p(np.asarray(x)/100000)
    return np.asarray(x,dtype=float)

class Tensor:
    """No extrapolation, no outcome-dependent hyperparameter or method selection."""
    def __init__(self,frame,keys,axes,col,transform=False):
        self.keys=keys;self.axes=[np.asarray(axes[k],float) for k in keys]
        self.val=frame.set_index(keys)[col].reindex(pd.MultiIndex.from_product(self.axes,names=keys)).to_numpy().reshape(tuple(map(len,self.axes)))
        if not np.isfinite(self.val).all():raise ValueError('Incomplete training grid')
        self.transform=transform
    def __call__(self,v):
        brackets=[]
        for k,a in zip(self.keys,self.axes):
            x=float(v[k])
            if not a[0]<=x<=a[-1]:raise ValueError('Extrapolation forbidden')
            hi=int(np.clip(np.searchsorted(a,x,side='right'),1,len(a)-1));lo=hi-1
            q,aa=(transformed(k,x),transformed(k,a)) if self.transform else (x,a)
            w=float((q-aa[lo])/(aa[hi]-aa[lo]))
            brackets.append(((lo,1-w),(hi,w)))
        return float(sum(self.val[tuple(i for i,w in combo)]*math.prod(w for i,w in combo) for combo in itertools.product(*brackets)))

class Surrogate:
    def __init__(self,p):
        self.p=p;d=read(ROOT/p['training']['projection']);assert len(d)==324 and not d.duplicated(KEYS).any()
        assert set(map(tuple,d[KEYS].to_numpy()))==set(itertools.product(*(p['grid'][k] for k in KEYS)))
        d['primary_inv']=d.primary_NO_mol_per_kg_primary+d.primary_NO2_mol_per_kg_primary
        d['exit_inv']=d.exit_NO_mol_per_kg_primary+d.exit_NO2_mol_per_kg_primary
        assert (d[['primary_inv','exit_inv','nox_lb_mmbtu_hhv']]>0).all().all()
        f=np.array([fuel_factor(r.h2_vol_pct,r.phi_primary,p['mass_constants']) for r in d.itertuples()])
        np.testing.assert_allclose(d.exit_inv*f,d.nox_lb_mmbtu_hhv,rtol=p['gates']['training_rate_reconstruction_rtol'],atol=1e-14)
        d['lograte']=np.log(d.nox_lb_mmbtu_hhv)
        d['logprimary']=np.log(d.primary_inv);d['logretention']=np.log(d.exit_inv/d.primary_inv)
        a=d[KEYS[:3]+['logprimary']].drop_duplicates();assert len(a)==12
        self.linear=Tensor(d,KEYS,p['grid'],'nox_lb_mmbtu_hhv')
        self.lograte=Tensor(d,KEYS,p['grid'],'lograte')
        self.primary=Tensor(a,KEYS[:3],p['grid'],'logprimary',True)
        self.retention=Tensor(d,KEYS,p['grid'],'logretention',True)
        self.train=d
        m=read(ROOT/p['alternative']['projection']);assert len(m)==144 and not m.duplicated(KEYS).any()
        ratio=m.exit_NOx_mol_per_kg_primary_CRECK159/m.exit_NOx_mol_per_kg_primary_GRI30
        assert np.isfinite(ratio).all() and (ratio>0).all()
        self.mech_lo=min(1.,float(ratio.min()));self.mech_hi=max(1.,float(ratio.max()))
        self.mech_bounds={k:(float(m[k].min()),float(m[k].max())) for k in KEYS}

    def assess(self,v):
        errors=[]
        for k,val in self.p['fixed_context'].items():
            if k not in v or v[k] is None:errors.append('missing:'+k)
            elif v[k]!=val:errors.append('unsupported:'+k)
        for k in KEYS:
            x=v.get(k)
            if not finite_number(x):errors.append('missing_or_invalid:'+k)
            elif not min(self.p['grid'][k])<=x<=max(self.p['grid'][k]):errors.append('out_of_domain:'+k)
        return errors
    def context(self,v):return dict(self.p['fixed_context'])|dict(v)
    def predict(self,v,q=None):
        errors=self.assess(v)
        if errors:return {'status':'NOT_COMPARABLE','reason':';'.join(errors)}
        phy=math.exp(self.primary(v)+self.retention(v))*fuel_factor(v['h2_vol_pct'],v['phi_primary'],self.p['mass_constants'])
        result=dict(status='CONDITIONAL_SYNTHETIC',reason='',linear_rate=self.linear(v),log_rate=math.exp(self.lograte(v)),physics_inventory_log=phy)
        inside=all(lo<=v[k]<=hi for k,(lo,hi) in self.mech_bounds.items())
        result['mechanism_status']='ARCHIVE_ENVELOPE_ONLY' if inside else 'NO_MECHANISM_ENVELOPE'
        if q is not None:
            result.update(interval_lower=phy*math.exp(-q),interval_upper=phy*math.exp(q))
            result.update(mechanism_lower=result['interval_lower']*self.mech_lo if inside else np.nan,mechanism_upper=result['interval_upper']*self.mech_hi if inside else np.nan)
        return result

def calibrate(d):
    """One max-log-error score per primary group; no test values accepted."""
    assert set(d.split)=={'calibration'} and d.group_id.nunique()==12 and len(d)==72
    z=d.copy();z['score']=np.abs(np.log(z.nox_lb_mmbtu_hhv/z[PRIMARY]))
    scores=z.groupby('group_id',sort=True).score.max().reset_index()
    k=math.ceil((len(scores)+1)*.8)
    q=float(np.sort(scores.score)[k-1])
    return q,k,scores

def error_metrics(d,label):
    rows=[]
    for method in METHODS:
        actual=d.nox_lb_mmbtu_hhv.to_numpy();pred=d[method].to_numpy();ape=np.abs(pred/actual-1)
        rows.append(dict(split=label,method=method,rows=len(d),groups=d.group_id.nunique(),mae=float(np.mean(abs(pred-actual))),rmse=float(np.sqrt(np.mean((pred-actual)**2))),median_APE=float(np.median(ape)),p90_APE=float(np.quantile(ape,.9)),max_APE=float(ape.max()),log_RMSE=float(np.sqrt(np.mean(np.log(pred/actual)**2)))))
    return rows

def sensitivity(model,q):
    # Discrete scenario envelope, not confidence distribution or inverse inference.
    rows=[];ranges=[];oat=[]
    axes={k:model.p['grid'][k] for k in KEYS[2:]}
    for p,h in [(8.,15.),(15.,10.)]:
        group=f'P{p:g}_H{h:g}'
        for v in itertools.product(*(axes[k] for k in KEYS[2:])):
            point=dict(p_bar=p,h2_vol_pct=h,**dict(zip(KEYS[2:],v)));r=model.predict(model.context(point),q)
            rows.append(dict(group=group,**point,predicted=r[PRIMARY],lower=r['interval_lower'],upper=r['interval_upper']))
        base=dict(p_bar=p,h2_vol_pct=h,phi_primary=.55,air_mass_per_primary=.25,specific_UA_W_per_kg_K=100000,quench_ms=5)
        for k in KEYS[2:]:
            a=[model.predict(model.context(base|{k:v}),q)[PRIMARY] for v in axes[k]]
            oat.append(dict(group=group,variable=k,min_rate=min(a),max_rate=max(a),max_to_min=max(a)/min(a)))
    d=pd.DataFrame(rows)
    for k,g in d.groupby('group'):
        ranges.append(dict(group=k,scenarios=len(g),min_rate=g.predicted.min(),max_rate=g.predicted.max(),max_to_min=g.predicted.max()/g.predicted.min(),min_interval=g.lower.min(),max_interval=g.upper.max(),status='CONDITIONAL_GRID_NOT_PROBABILITY'))
    return d,pd.DataFrame(ranges),pd.DataFrame(oat)

def ood(model):
    base=model.context(dict(p_bar=10,h2_vol_pct=15,phi_primary=.5,air_mass_per_primary=.3,specific_UA_W_per_kg_K=100000,quench_ms=5))
    checks=[('pressure_low',{'p_bar':3}),('H2_high',{'h2_vol_pct':40}),('phi_low',{'phi_primary':.4}),('time_high',{'quench_ms':25}),('UA_high',{'specific_UA_W_per_kg_K':600000}),('unknown_phi',{'phi_primary':None}),('unknown_T',{'T_in_K':None}),('changed_T',{'T_in_K':750}),('changed_PSR',{'psr_actual_ms':3}),('unknown_fuel',{'h2_vol_pct':None}),('wrong_basis',{'energy_basis':'LHV'}),('wrong_boundary',{'boundary':'stack'})]
    rows=[]
    for name,val in checks:
        x=model.predict(base|val)
        assert x['status']=='NOT_COMPARABLE' and PRIMARY not in x
        rows.append(dict(case=name,status=x['status'],reason=x['reason']))
    return pd.DataFrame(rows)

def run(out):
    out=Path(out);p=protocol();m=Surrogate(p);direct=read(out/'direct.csv')
    gri=direct[direct.mechanism=='GRI30'].copy();alt=direct[direct.mechanism=='CRECK159'].copy()
    assert len(gri)==160 and len(alt)==16
    point=[m.predict(m.context(r)) for r in gri.to_dict('records')]
    d=pd.concat([gri.reset_index(drop=True),pd.DataFrame(point)],axis=1)
    assert (d.status=='CONDITIONAL_SYNTHETIC').all()
    q,rank,scores=calibrate(d[d.split=='calibration'])
    d['interval_lower']=d[PRIMARY]*math.exp(-q);d['interval_upper']=d[PRIMARY]*math.exp(q)
    d['covered']=d.nox_lb_mmbtu_hhv.between(d.interval_lower,d.interval_upper)
    d['APE']=np.abs(d[PRIMARY]/d.nox_lb_mmbtu_hhv-1)
    d['mechanism_lower']=np.where(d.mechanism_status=='ARCHIVE_ENVELOPE_ONLY',d.interval_lower*m.mech_lo,np.nan)
    d['mechanism_upper']=np.where(d.mechanism_status=='ARCHIVE_ENVELOPE_ONLY',d.interval_upper*m.mech_hi,np.nan)
    metrics=pd.DataFrame([r for split,g in d.groupby('split',sort=False) for r in error_metrics(g,split)])
    groups=d.groupby(['split','group_id']).agg(rows=('case_id','size'),covered_rows=('covered','sum'),group_covered=('covered','all'),max_APE=('APE','max')).reset_index()
    a=d[d.split=='mechanism_test'].merge(alt[['case_id','nox_lb_mmbtu_hhv','exit_NO_mol_per_kg_primary','exit_NO2_mol_per_kg_primary']],on='case_id',validate='one_to_one',suffixes=('_gri','_creck'))
    a['rate_ratio']=a.nox_lb_mmbtu_hhv_creck/a.nox_lb_mmbtu_hhv_gri
    a['inventory_ratio']=(a.exit_NO_mol_per_kg_primary_creck+a.exit_NO2_mol_per_kg_primary_creck)/(a.exit_NO_mol_per_kg_primary_gri+a.exit_NO2_mol_per_kg_primary_gri)
    a['ratio_envelope_covered']=a.inventory_ratio.between(m.mech_lo,m.mech_hi)
    a['combined_envelope_covered']=a.nox_lb_mmbtu_hhv_creck.between(a.mechanism_lower,a.mechanism_upper)
    paircols=['case_id','group_id']+KEYS+['nox_lb_mmbtu_hhv_gri','nox_lb_mmbtu_hhv_creck','rate_ratio','inventory_ratio',PRIMARY,'mechanism_lower','mechanism_upper','ratio_envelope_covered','combined_envelope_covered']
    a=a[paircols]
    sr,sm,o=sensitivity(m,q);oodr=ood(m)
    test=d[d.split=='test'];tg=groups[groups.split=='test'];tmet=metrics[(metrics.split=='test')&(metrics.method==PRIMARY)].iloc[0]
    g=p['gates'];gate=[]
    for name,val,bound,op in [('median_APE',tmet.median_APE,g['median_APE_max'],'<='),('p90_APE',tmet.p90_APE,g['p90_APE_max'],'<='),('group_coverage',tg.group_covered.mean(),g['test_group_coverage_min'],'>='),('interval_upper_lower_ratio',math.exp(2*q),g['interval_upper_lower_ratio_max'],'<='),('mechanism_ratio_envelope_coverage',a.ratio_envelope_covered.mean(),g['mechanism_ratio_envelope_coverage_min'],'>='),('mechanism_combined_envelope_coverage',a.combined_envelope_covered.mean(),g['mechanism_combined_envelope_coverage_min'],'>=')]:
        gate.append(dict(gate=name,value=val,bound=bound,criterion=op,status='pass' if (val<=bound if op=='<=' else val>=bound) else 'fail'))
    gates=pd.DataFrame(gate)
    # Exact grid replay checks on every method.
    for r in m.train.to_dict('records'):
        pr=m.predict(m.context(r))
        for method in METHODS:np.testing.assert_allclose(pr[method],r['nox_lb_mmbtu_hhv'],rtol=1e-10,atol=1e-14)
    for name,frame in [('predictions',d),('metrics',metrics),('calibration_scores',scores),('group_metrics',groups),('mechanism_test',a),('sensitivity_grid',sr),('sensitivity_summary',sm),('sensitivity_oat',o),('ood_checks',oodr),('gates',gates)]:frame.to_csv(out/(name+'.csv'),index=False)
    manifest=dict(protocol=p['protocol'],protocol_sha256=digest(P),train_rows=324,models=list(METHODS),primary=PRIMARY,calibration_rows=72,test_rows=72,mechanism_test_pairs=16,calibration_groups=12,test_groups=12,calibration_rank=rank,calibration_log_radius=q,test_row_coverage=float(test.covered.mean()),test_group_coverage=float(tg.group_covered.mean()),mechanism_ratio_envelope=[m.mech_lo,m.mech_hi],mechanism_ratio_coverage=float(a.ratio_envelope_covered.mean()),mechanism_combined_coverage=float(a.combined_envelope_covered.mean()),ood_rejections=len(oodr),grid_checks=324*3,field_predictions=0,qualification='synthetic_gates_pass' if (gates.status=='pass').all() else 'synthetic_gates_failed')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(metrics.to_string(index=False));print(gates.to_string(index=False));print(json.dumps(manifest,indent=2));print(sm.to_string(index=False))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--output',default='results/v0.10-surrogate');run(a.parse_args().output)
