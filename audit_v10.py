"""Reconstruct direct chemistry identities, calibration and frozen test metrics."""
import argparse,json,math,itertools
from pathlib import Path
import numpy as np
import pandas as pd
from generate_v10 import ROOT,KEYS,protocol
from conditional_surrogate import Surrogate,PRIMARY,METHODS,fuel_factor,read

def audit(out):
    o=Path(out);p=protocol();m=Surrogate(p);g=p['gates'];physical=g['primary_and_parcel_gates']
    d=read(o/'direct.csv');pr=read(o/'direct_primaries.csv');pred=read(o/'predictions.csv');mech=read(o/'mechanism_test.csv')
    design=read(ROOT/p['design']['path'])
    assert len(d)==176 and len(pr)==32 and len(pred)==160 and len(mech)==16
    assert not d.duplicated(['case_id','mechanism']).any() and not pr.duplicated(['group_id','mechanism']).any()
    assert (design[design.split.isin(['calibration','test'])].groupby('group_id').size()==6).all()
    assert (design[design.split=='mechanism_test'].groupby('group_id').size()==4).all()
    assert (design.groupby('trajectory').size()==2).all()
    assert design.groupby('split').group_id.nunique().to_dict()=={'calibration':12,'test':12,'mechanism_test':4}
    keys=['split','group_id','trajectory','case_id']+KEYS
    for label,ref in [('GRI30',design),('CRECK159',design.query("split=='mechanism_test'"))]:
        actual=d[d.mechanism==label][keys]
        pd.testing.assert_frame_equal(actual.reset_index(drop=True),ref[keys].reset_index(drop=True),check_dtype=False,check_exact=True)
    assert not set(design.query("split=='calibration'").group_id)&set(design.query("split=='test'").group_id)
    train=m.train
    assert not set(map(tuple,train[KEYS[:3]].to_numpy()))&set(map(tuple,design[KEYS[:3]].to_numpy()))
    assert len(design[['group_id']+KEYS[:3]].drop_duplicates())==28
    assert len(design[KEYS[:3]].drop_duplicates())==28
    def close(a,b,rtol=1e-10,atol=1e-12):np.testing.assert_allclose(a,b,rtol=rtol,atol=atol)
    c=p['mass_constants'];tot=(d.exit_NO_mol_per_kg_primary+d.exit_NO2_mol_per_kg_primary)
    assert (d.exit_NO_mol_per_kg_primary>=0).all() and (d.exit_NO2_mol_per_kg_primary>=0).all()
    assert (tot>0).all() and (d.fuel_mass_fraction>0).all() and (d.hhv_J_kg>0).all()
    rec=tot*c['NO2_kg_mol']*c['J_MMBtu']/(c['kg_lb']*d.fuel_mass_fraction*d.hhv_J_kg)
    close(rec,d.nox_lb_mmbtu_hhv)
    close(d.nox_lb_mmbtu_hhv,tot*np.array([fuel_factor(r.h2_vol_pct,r.phi_primary,c) for r in d.itertuples()]),rtol=1e-8)
    j=d.merge(pr,on=['mechanism','group_id','split']+KEYS[:3],validate='many_to_one',suffixes=('_exit','_primary'))
    for k in ('fuel_mass_fraction','hhv_J_kg','primary_NOx_mol_per_kg_primary'):close(j[k+'_exit'],j[k+'_primary'])
    assert pr.actual_psr_ms.between(2*(1-1e-5),2*(1+1e-5)).all()
    for k in [x for x in pr.columns if 'residual' in x]:assert pr[k].abs().max()<=1e-5,k
    for k in ('mass_residual','element_residual','pressure_residual'):assert d[k].abs().max()<=physical['mass_relative'],k
    for k in ('mix_element_residual','mix_enthalpy_residual_scaled','mix_species_residual'):assert d[k].abs().max()<=physical['mix_scaled'],k
    assert d.energy_residual_scaled.abs().max()<=physical['parcel_energy_scaled']
    meta=json.loads((o/'mechanism_provenance.json').read_text())
    assert meta['source_sha256']=={k:v['sha256'] for k,v in p['alternative']['source']['source_files'].items()} and meta['species']==159 and meta['reactions']==2459 and meta['finite_rate_probes']==10
    assert len(meta['canonical_without_conversion_date_sha256'])==64
    gri=d[d.mechanism=='GRI30'].reset_index(drop=True)
    pd.testing.assert_frame_equal(pred[gri.columns],gri,check_dtype=False,check_exact=True)
    for r in pred.to_dict('records'):
        features={k:r[k] for k in KEYS} # no labels supplied
        z=m.predict(m.context(features))
        for method in METHODS:close(r[method],z[method])
    cal=pred.query("split=='calibration'").copy()
    cal['score']=abs(np.log(cal.nox_lb_mmbtu_hhv/cal[PRIMARY]))
    scores=cal.groupby('group_id').score.max().reset_index()
    pd.testing.assert_frame_equal(scores,read(o/'calibration_scores.csv'),check_dtype=False,rtol=1e-10,atol=1e-12)
    rank=math.ceil(13*.8);q=sorted(scores.score)[rank-1]
    close(pred.interval_lower,pred[PRIMARY]*np.exp(-q));close(pred.interval_upper,pred[PRIMARY]*np.exp(q))
    np.testing.assert_array_equal(pred.covered,pred.nox_lb_mmbtu_hhv.between(pred.interval_lower,pred.interval_upper))
    close(pred.APE,abs(pred[PRIMARY]/pred.nox_lb_mmbtu_hhv-1))
    gm=pred.groupby(['split','group_id']).agg(rows=('case_id','size'),covered_rows=('covered','sum'),group_covered=('covered','all'),max_APE=('APE','max')).reset_index()
    pd.testing.assert_frame_equal(gm,read(o/'group_metrics.csv'),check_dtype=False,rtol=1e-10,atol=1e-12)
    mt=read(o/'metrics.csv')
    for r in mt.itertuples():
        a=pred[pred.split==r.split];y=a.nox_lb_mmbtu_hhv;v=a[r.method];ap=abs(v/y-1)
        for k,b in dict(rows=len(a),groups=a.group_id.nunique(),mae=abs(v-y).mean(),rmse=np.sqrt(((v-y)**2).mean()),median_APE=np.median(ap),p90_APE=np.quantile(ap,.9),max_APE=ap.max(),log_RMSE=np.sqrt((np.log(v/y)**2).mean())).items():close(getattr(r,k),b)
    j=mech.merge(d[d.mechanism=='CRECK159'][['case_id','nox_lb_mmbtu_hhv','exit_NO_mol_per_kg_primary','exit_NO2_mol_per_kg_primary']],on='case_id',validate='one_to_one')
    close(j.nox_lb_mmbtu_hhv_creck,j.nox_lb_mmbtu_hhv)
    jg=mech.merge(gri[['case_id','nox_lb_mmbtu_hhv','exit_NO_mol_per_kg_primary','exit_NO2_mol_per_kg_primary']],on='case_id',validate='one_to_one')
    close(jg.nox_lb_mmbtu_hhv_gri,jg.nox_lb_mmbtu_hhv)
    close(mech.rate_ratio,mech.nox_lb_mmbtu_hhv_creck/mech.nox_lb_mmbtu_hhv_gri)
    close(mech.inventory_ratio,(j.exit_NO_mol_per_kg_primary+j.exit_NO2_mol_per_kg_primary)/(jg.exit_NO_mol_per_kg_primary+jg.exit_NO2_mol_per_kg_primary))
    np.testing.assert_array_equal(mech.ratio_envelope_covered,mech.inventory_ratio.between(m.mech_lo,m.mech_hi))
    np.testing.assert_array_equal(mech.combined_envelope_covered,mech.nox_lb_mmbtu_hhv_creck.between(mech.mechanism_lower,mech.mechanism_upper))
    t=mt[(mt.split=='test')&(mt.method==PRIMARY)].iloc[0];tg=gm.query("split=='test'")
    expected=[(t.median_APE,g['median_APE_max'],'<='),(t.p90_APE,g['p90_APE_max'],'<='),(tg.group_covered.mean(),g['test_group_coverage_min'],'>='),(math.exp(2*q),g['interval_upper_lower_ratio_max'],'<='),(mech.ratio_envelope_covered.mean(),g['mechanism_ratio_envelope_coverage_min'],'>='),(mech.combined_envelope_covered.mean(),g['mechanism_combined_envelope_coverage_min'],'>=')]
    gates=read(o/'gates.csv');assert len(gates)==6
    for r,(v,b,op) in zip(gates.itertuples(),expected):
        close(r.value,v);assert r.bound==b and r.criterion==op and r.status==('pass' if (v<=b if op=='<=' else v>=b) else 'fail')
    sens=read(o/'sensitivity_grid.csv');summary=read(o/'sensitivity_summary.csv')
    assert len(sens)==162 and len(summary)==2
    for r in sens.to_dict('records'):
        z=m.predict(m.context({k:r[k] for k in KEYS}),q);close(r['predicted'],z[PRIMARY]);close(r['lower'],z['interval_lower']);close(r['upper'],z['interval_upper'])
    for r in summary.itertuples():
        a=sens[sens.group==r.group];close(r.min_rate,a.predicted.min());close(r.max_rate,a.predicted.max());close(r.max_to_min,r.max_rate/r.min_rate)
    ood=read(o/'ood_checks.csv');assert len(ood)==12 and (ood.status=='NOT_COMPARABLE').all()
    man=json.loads((o/'manifest.json').read_text());close(man['calibration_log_radius'],q);assert man['field_predictions']==0
    receipt=dict(status='pass',direct_rows=len(d),primary_states=len(pr),frozen_keys_exact=True,calibration_groups=12,test_groups=12,field_predictions=0,
                 max_parcel_energy_scaled=float(d.energy_residual_scaled.abs().max()),max_primary_residual=float(pr[[k for k in pr.columns if 'residual' in k]].abs().max().max()),gates_passed=int((gates.status=='pass').sum()),gates_total=6,mechanism_ratio_misses=int((~mech.ratio_envelope_covered).sum()))
    (o/'audit.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt,indent=2))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--output',default='results/v0.10-surrogate');audit(a.parse_args().output)
