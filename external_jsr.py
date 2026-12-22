"""v0.11: conditional laboratory JSR comparison, distinct from turbine surrogate."""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np
import pandas as pd
from physical_bridge import ROOT, digest, protocol as bridge_protocol, load_upstream
from generate_v10 import protocol as v10_protocol, creck_source

P=ROOT/'data/benchmarks/v11_jsr_protocol.json'
BASIS='NO+NO2 ppmv dry @ 15% O2'
DESIGN=(('nominal',0.,1.),('T_minus20',-20.,1.),('T_plus20',20.,1.),('tau_minus10pct',0.,.9),('tau_plus10pct',0.,1.1))

def protocol():
    p=json.loads(P.read_text())
    assert p['protocol']=='TEB-v0.11-external-JSR-v1'
    assert digest(ROOT/p['source']['csv'])==p['source']['sha256']
    assert digest(ROOT/'data/benchmarks/v10_surrogate_protocol.json')==p['v10_protocol_sha256']
    d=pd.read_csv(ROOT/p['source']['csv'])
    assert d.case_id.is_unique and d.groupby('series').size().to_dict()==p['source']['counts']
    assert len(d)==39 and set(d.fuel)=={'CH4','H2'} and (d.pressure_Pa==101325).all()
    assert (d.measured_nox_ppmvd15>0).all() and (d.phi.between(0,1)).all()
    assert (d.h2_vol_pct==np.where(d.fuel=='H2',100,0)).all()
    known=d[d.source_table=='A1']
    corrected=correct_dry(known.measured_nox_ppmvd,known.measured_o2_dry_pct)
    assert np.max(np.abs(corrected-known.measured_nox_ppmvd15))<=p['gates']['reference_O2_reproduction_abs_ppm_for_A1']
    return p,d

def correct_dry(ppm,oxygen):
    if np.any(~np.isfinite(ppm)) or np.any(~np.isfinite(oxygen)) or np.any(np.asarray(ppm)<0) or np.any(np.asarray(oxygen)<0) or np.any(np.asarray(oxygen)>=20.8):
        raise ValueError('Invalid dry concentration or oxygen-reference correction')
    return ppm*(20.9-15.)/(20.9-oxygen)

def solve(ct,mixtures,q,mech,row,offset,mult,p):
    T=float(row.reactor_T_K+offset);tau=float(row.residence_ms*mult/1000);pin=float(row.pressure_Pa)
    feed=mixtures.make_unburnt(float(row.h2_vol_pct),float(row.phi),float(row.premix_C+273.15),pin,mech=str(mech))
    hot=q.copy_state(feed);hot.TP=T,pin;hot.equilibrate('TP')
    inlet=ct.Reservoir(feed,clone=False);out=ct.Reservoir(q.copy_state(hot),clone=False)
    r=ct.IdealGasConstPressureReactor(hot,energy='off',clone=False)
    r.volume=1e-4 # normalization only: actual inventory residence is controlled
    mdot=ct.MassFlowController(inlet,r,mdot=lambda t:r.mass/tau)
    exhaust=ct.PressureController(r,out,primary=mdot,K=1e-5)
    net=ct.ReactorNet([r]);net.rtol=p['reactor']['solver_rtol'];net.atol=p['reactor']['solver_atol']
    first,second=p['reactor']['horizon_tau']
    net.advance(first*tau)
    first_nox=q.pollutant_metrics(r.phase,1.)['NOx_ppmvd15']
    net.advance(second*tau)
    gas=r.phase;metrics=q.pollutant_metrics(gas,1.)
    dry=1.-float(gas['H2O'].X[0])
    xno=float(gas['NO'].X[0]);xno2=float(gas['NO2'].X[0])
    if min(xno,xno2)<0 or not 0<dry<=1:raise RuntimeError('Invalid predicted composition')
    actual_dry=1e6*(xno+xno2)/dry
    o2=100*float(gas['O2'].X[0])/dry
    predicted=float(correct_dry(actual_dry,o2))
    np.testing.assert_allclose(predicted,metrics['NOx_ppmvd15'],rtol=1e-12,atol=1e-10)
    yin=feed.Y;y=gas.Y
    residual=float(np.max(np.abs(yin-y+tau*gas.net_production_rates*gas.molecular_weights/gas.density)))
    elements=float(np.max(np.abs(q.element_vector(gas)-q.element_vector(feed))))
    tau_err=abs(r.mass/mdot.mass_flow_rate/tau-1)
    flow_err=abs(exhaust.mass_flow_rate/mdot.mass_flow_rate-1)
    refine=abs(predicted-first_nox)
    g=p['gates']
    if not (np.isfinite(y).all() and float(np.min(y))>=-1e-12 and max(residual,0)<=g['species_balance_abs'] and elements<=g['element_balance_abs'] and max(tau_err,flow_err)<=g['residence_relative'] and abs(gas.T-T)<1e-8 and abs(gas.P/pin-1)<1e-10 and refine<=g['refinement_nox_ppmvd15_abs']+g['refinement_nox_ppmvd15_rel']*abs(predicted)):
        raise RuntimeError(f'Numerical closure failed {row.case_id}: {residual=} {elements=} {tau_err=} {flow_err=} {refine=}')
    return dict(predicted_nox_ppmvd15=predicted,predicted_nox_ppmvd=actual_dry,predicted_o2_dry_pct=o2,NO_wet_x=xno,NO2_wet_x=xno2,H2O_wet_x=1-dry,predicted_CO_ppmvd=metrics['CO_ppmvd'],actual_residence_ms=1000*r.mass/mdot.mass_flow_rate,implied_heat_removed_J_per_kg=float(feed.enthalpy_mass-gas.enthalpy_mass),species_balance_abs=residual,element_balance_abs=elements,residence_relative=tau_err,flow_relative=flow_err,refinement_abs_ppm=refine)

def summarize(rows,measurements,p):
    nominal=rows[rows.scenario=='nominal'].merge(measurements[['case_id','measured_nox_ppmvd15','measured_o2_dry_pct','measured_nox_ppmvd']],on='case_id',validate='many_to_one')
    nominal['error_ppm']=nominal.predicted_nox_ppmvd15-nominal.measured_nox_ppmvd15
    nominal['absolute_error_ppm']=nominal.error_ppm.abs()
    nominal['ape_pct']=100*nominal.absolute_error_ppm/nominal.measured_nox_ppmvd15
    nominal['o2_error_percentage_points']=nominal.predicted_o2_dry_pct-nominal.measured_o2_dry_pct
    nominal['uncorrected_nox_error_ppm']=nominal.predicted_nox_ppmvd-nominal.measured_nox_ppmvd
    env=rows.groupby(['case_id','mechanism']).predicted_nox_ppmvd15.agg(sensitivity_min='min',sensitivity_max='max').reset_index()
    nominal=nominal.merge(env,on=['case_id','mechanism'],validate='one_to_one')
    nominal['in_sensitivity_range']=nominal.measured_nox_ppmvd15.between(nominal.sensitivity_min,nominal.sensitivity_max)
    summary=[]
    for (mech,series),a in nominal.groupby(['mechanism','series'],sort=True):
        frac=float((a.absolute_error_ppm<=p['gates']['exploratory_accuracy_abs_ppm']).mean())
        summary.append(dict(mechanism=mech,series=series,n=len(a),observed_min=float(a.measured_nox_ppmvd15.min()),observed_max=float(a.measured_nox_ppmvd15.max()),mae_ppm=float(a.absolute_error_ppm.mean()),rmse_ppm=float(np.sqrt(np.mean(a.error_ppm**2))),bias_ppm=float(a.error_ppm.mean()),median_ape_pct=float(a.ape_pct.median()),within_1ppm_count=int((a.absolute_error_ppm<=p['gates']['exploratory_accuracy_abs_ppm']).sum()),within_1ppm_fraction=frac,descriptive_gate='PASS' if frac>=p['gates']['exploratory_accuracy_fraction_per_series'] else 'FAIL',sensitivity_covered=int(a.in_sensitivity_range.sum()),o2_observed_rows=int(a.measured_o2_dry_pct.notna().sum()),o2_mae_percentage_points=float(a.o2_error_percentage_points.abs().mean()) if a.measured_o2_dry_pct.notna().any() else None))
    return nominal,pd.DataFrame(summary)

def generate(upstream,cache,output):
    p,d=protocol();v10=v10_protocol()
    ct,q,mixtures,r,n=load_upstream(upstream,bridge_protocol())
    alt,meta=creck_source(v10,cache)
    rows=[]
    for label,mech in [('GRI30','gri30.yaml'),('CRECK159',str(alt))]:
        for row in d.itertuples(index=False):
            for scenario,offset,mult in DESIGN:
                s=solve(ct,mixtures,q,mech,row,offset,mult,p)
                rows.append(dict(case_id=row.case_id,series=row.series,mechanism=label,scenario=scenario,reactor_T_K=row.reactor_T_K+offset,residence_ms=row.residence_ms*mult,phi=row.phi,pressure_Pa=row.pressure_Pa,h2_vol_pct=row.h2_vol_pct,**s))
            print('JSR',label,row.case_id,flush=True)
    full=pd.DataFrame(rows)
    assert len(full)==390 and not full.duplicated(['case_id','mechanism','scenario']).any()
    nominal,summary=summarize(full,d,p)
    assert len(nominal)==78 and len(summary)==6
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    for name,frame in [('direct.csv',full),('comparison.csv',nominal),('metrics.csv',summary)]:
        frame.to_csv(out/name,index=False)
    closure={k:float(full[k].max()) for k in ['species_balance_abs','element_balance_abs','residence_relative','flow_relative','refinement_abs_ppm']}
    receipt=dict(source_rows=len(d),nominal_comparisons=len(nominal),direct_solves=len(full),series_groups=3,measured_field_rows_comparable_to_v10=0,mechanism_provenance=meta,closure_maxima=closure,descriptive_accuracy_gates_pass=int((summary.descriptive_gate=='PASS').sum()),descriptive_accuracy_gates_total=len(summary),protocol_sha256=digest(P),source_sha256=p['source']['sha256'],basis=BASIS,scope=p['qualification'])
    (out/'manifest.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(summary.to_string(index=False),flush=True);print(json.dumps(receipt,indent=2),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--upstream',required=True);a.add_argument('--cache',default='reference');a.add_argument('--output',default='results/v0.11-jsr');z=a.parse_args();generate(z.upstream,z.cache,z.output)
