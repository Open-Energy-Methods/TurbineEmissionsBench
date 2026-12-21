"""v0.9: pinned CombustionBench forward scenarios; never predict measured labels."""
from __future__ import annotations
import argparse, hashlib, itertools, json, math, sys
from numbers import Real
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
PROTOCOL=ROOT/'data/benchmarks/v09_physical_bridge_protocol.json'
KEYS=['p_bar','h2_vol_pct','phi_primary','air_mass_per_primary','specific_UA_W_per_kg_K','quench_ms']
J_PER_MMBTU=1055055852.62
KG_PER_LB=.45359237
NO2_MW=.046005 # kg/mol, Cantera GRI atomic masses
SPECIES=('NO','NO2','CO')
REPORT='NO2_EQUIVALENT'
STAGES=('primary_pfr_exit','frozen_mix','parcel_exit')

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def positive(v,label):
    if isinstance(v,bool) or not isinstance(v,Real) or not math.isfinite(v) or v<=0:raise ValueError(f'{label} must be finite and positive')
    return float(v)

def nonnegative(v,label):
    if isinstance(v,bool) or not isinstance(v,Real) or not math.isfinite(v) or v<0:raise ValueError(f'{label} must be finite and nonnegative')
    return float(v)

def nox_rate(no_mol_s,no2_mol_s,fuel_kg_s,energy_J_kg,*,energy_basis,reporting):
    """NO and NO2 mol/s -> NO2-equivalent kg/s and lb/MMBtu, explicit convention."""
    if energy_basis not in ('HHV','LHV'):raise ValueError('Explicit HHV or LHV required')
    if reporting!=REPORT:raise ValueError('Only explicit NO2-equivalent reporting is supported')
    n=nonnegative(no_mol_s,'NO mol/s')+nonnegative(no2_mol_s,'NO2 mol/s')
    e=positive(fuel_kg_s,'fuel kg/s')*positive(energy_J_kg,'energy J/kg')
    positive(e,'fuel energy J/s')
    kg_s=n*NO2_MW
    rate=kg_s/e*J_PER_MMBTU/KG_PER_LB
    if not math.isfinite(rate):raise ValueError('Nonfinite output')
    return dict(nox_kg_s=kg_s,fuel_energy_W=e,nox_lb_mmbtu=rate)

def rate_from_wet_moles(x_no,x_no2,total_mol_s,fuel_kg_s,energy_J_kg,*,mole_basis,energy_basis,reporting):
    """Concentration alone is rejected; the wet molar flow is mandatory."""
    if mole_basis!='WET_MOLE_FRACTION':raise ValueError('Need wet mole fraction and wet total molar flow')
    a=nonnegative(x_no,'NO mole fraction');b=nonnegative(x_no2,'NO2 mole fraction')
    if a+b>1:raise ValueError('Invalid mole fractions')
    f=positive(total_mol_s,'total molar flow')
    return nox_rate(a*f,b*f,fuel_kg_s,energy_J_kg,energy_basis=energy_basis,reporting=reporting)

def heating_values(ct,h2_frac):
    """Complete stoichiometric oxidation at 298.15 K, fuel-only energy; Cantera thermochemistry."""
    if not math.isfinite(h2_frac) or not 0<=h2_frac<=1:raise ValueError('Fuel mole fraction')
    c=1-h2_frac;h=h2_frac;gas=ct.Solution('gri30.yaml')
    gas.TPX=298.15,101325,{'CH4':c,'H2':h,'O2':2*c+.5*h}
    yfuel=float(gas['CH4'].Y[0]+gas['H2'].Y[0]);hr=gas.enthalpy_mass
    gas.TPX=298.15,101325,{'CO2':c,'H2O':2*c+h}
    hp=gas.enthalpy_mass;ywater=float(gas['H2O'].Y[0])
    lhv=(hr-hp)/yfuel
    water=ct.Water();water.TQ=298.15,0;hl=water.h;water.TQ=298.15,1;hv=water.h
    hhv=lhv+(hv-hl)*ywater/yfuel
    if not 0<lhv<hhv:raise RuntimeError('Invalid heating values')
    return float(lhv),float(hhv)

def protocol():
    p=json.loads(PROTOCOL.read_text())
    if p['protocol']!='TEB-v0.9-physical-bridge-v1' or p['rate_convention']['MW_NO2_kg_per_mol']!=NO2_MW:raise ValueError('Protocol mismatch')
    ref=p['historical_reference']
    if digest(ROOT/ref['projection'])!=ref['projection_sha256']:raise ValueError('Historical reference hash mismatch')
    return p

def load_upstream(upstream,p):
    import cantera as ct
    if ct.__version__!=p['mechanism']['cantera']:raise ValueError('Cantera version mismatch')
    paths=[Path(d)/'gri30.yaml' for d in ct.get_data_directories()]
    mech=next((x for x in paths if x.is_file()),None)
    if mech is None or digest(mech)!=p['mechanism']['sha256']:raise ValueError('GRI mechanism hash mismatch')
    upstream=Path(upstream).resolve()
    for path,sha in p['upstream_files_sha256'].items():
        if digest(upstream/path)!=sha:raise ValueError('Pinned upstream source mismatch: '+path)
    sys.path.insert(0,str(upstream))
    from combustion_bench import quench,mixtures,residence_audit,reactor_network
    for m in (quench,mixtures,residence_audit,reactor_network):
        if not Path(m.__file__).resolve().is_relative_to(upstream):raise ValueError('Wrong upstream module')
    return ct,quench,mixtures,residence_audit,reactor_network

def primary_id(key):
    return f"P{key['p_bar']:g}-H{key['h2_vol_pct']:g}-PHI{key['phi_primary']:.2f}"
def stage_id(key,stage):
    i=primary_id(key)
    if stage=='primary_pfr_exit':return i+'-PRIMARY'
    i+=f"-A{key['air_mass_per_primary']:g}"
    if stage=='frozen_mix':return i+'-MIX'
    return i+f"-UA{key['specific_UA_W_per_kg_K']:g}-T{key['quench_ms']:g}"

def stage_record(gas,quench,key,stage,primary_flow,fuel_flow,lhv,hhv,air_ratio,expected_elements,protocol):
    """Convert actual gas state by two independent mass/molar-flow routes."""
    mdot=primary_flow*(1+air_ratio);total_mol=1000*mdot/gas.mean_molecular_weight
    out=dict(**key,stage_id=stage_id(key,stage),primary_id=primary_id(key),stage=stage,kind='SYNTHETIC_FORWARD',field_status='NOT_COMPARABLE',reporting=REPORT,
             mole_basis='WET_MOLE_FRACTION',mass_flow_kg_s=mdot,primary_mass_flow_kg_s=primary_flow,
             fuel_mass_flow_kg_s=fuel_flow,fuel_lhv_J_kg=lhv,fuel_hhv_J_kg=hhv,
             T_K=float(gas.T),P_Pa=float(gas.P),mean_molecular_weight_kg_kmol=float(gas.mean_molecular_weight),
             total_mol_s=float(total_mol),water_wet_mole_fraction=float(gas['H2O'].X[0]),
             element_residual=float(np.max(np.abs(quench.element_vector(gas)-expected_elements))))
    if abs(float(gas['NO2'].molecular_weights[0])/1000-NO2_MW)>1e-12:raise RuntimeError('NO2 mass basis mismatch')
    pm=quench.pollutant_metrics(gas,1+air_ratio)
    for sp in SPECIES:
        x=float(gas[sp].X[0]);y=float(gas[sp].Y[0])
        if min(x,y)<-1e-10:raise RuntimeError('Negative species state')
        out[sp+'_wet_x']=max(0.,x);out[sp+'_mass_fraction']=max(0.,y)
        out[sp+'_mw_kg_mol']=float(gas[sp].molecular_weights[0])/1000
        out[sp+'_mol_per_kg_primary']=pm[sp+'_mol_per_kg_primary']
        out[sp+'_mol_s']=out[sp+'_wet_x']*total_mol
        out[sp+'_kg_s']=out[sp+'_mol_s']*out[sp+'_mw_kg_mol']
        np.testing.assert_allclose(out[sp+'_mol_s'],pm[sp+'_mol_per_kg_primary']*primary_flow,rtol=1e-10,atol=1e-15)
    for b,hv in [('LHV',lhv),('HHV',hhv)]:
        a=rate_from_wet_moles(out['NO_wet_x'],out['NO2_wet_x'],total_mol,fuel_flow,hv,mole_basis=out['mole_basis'],energy_basis=b,reporting=REPORT)
        b2=nox_rate(pm['NO_mol_per_kg_primary']*primary_flow,pm['NO2_mol_per_kg_primary']*primary_flow,fuel_flow,hv,energy_basis=b,reporting=REPORT)
        np.testing.assert_allclose(a['nox_lb_mmbtu'],b2['nox_lb_mmbtu'],rtol=protocol['gates']['rate_path_relative'],atol=protocol['gates']['rate_path_absolute_lb_mmbtu'])
        out['fuel_energy_W_'+b.lower()]=a['fuel_energy_W'];out['nox_lb_mmbtu_'+b.lower()]=a['nox_lb_mmbtu'];out['nox_kg_s']=a['nox_kg_s']
    if out['element_residual']>protocol['gates']['element_mass_fraction_absolute']:raise RuntimeError('Stage elemental balance')
    return out

MISSING=('exact_fuel_composition_H2_fraction','combustor_inlet_T_P','combustor_equivalence_ratio_or_air_fuel_flow','residence_time_and_stage_model','matched_outlet_boundary_and_flow','documented_matching_NOx_and_energy_reporting_basis')
def field_readiness(p):
    """Structural missingness for the schema used by earlier benchmark, not raw data imputation."""
    src=p['field_sources'];files=[('results/evidence-v0.8/manifest.json','v08_manifest_sha256'),('results/evidence-v0.8/metrics.csv','v08_metrics_sha256'),('data/source_manifest.json','uci_manifest_sha256')]
    for name,key in files:
        if digest(ROOT/name)!=src[key]:raise ValueError('Field provenance mismatch: '+name)
    m=pd.read_csv(ROOT/files[1][0]);subset=m[(m.policy=='v07_reference')&(m.group=='state')]
    manifest=json.loads((ROOT/files[0][0]).read_text())
    if subset.n.sum()!=manifest['test_rows']:raise ValueError('Field cohort mismatch')
    rows=[]
    for r in subset.itertuples():
        rows.append(dict(source='EPA_v08_evaluation',cohort=r.scenario,state_or_year=r.value,rows=int(r.n),eligible_for_matching=0,not_comparable_rows=int(r.n),status='NOT_COMPARABLE',reason=';'.join(MISSING),reported_endpoint='NOx rate lb/MMBtu'))
    rows.append(dict(source='EPA_v08_evaluation',cohort='v0.7_VT_no_eligible',state_or_year='VT',rows=0,eligible_for_matching=0,not_comparable_rows=0,status='NO_ELIGIBLE_ROWS',reason='No eligible benchmark observations',reported_endpoint='NOx rate lb/MMBtu'))
    u=json.loads((ROOT/files[2][0]).read_text())
    for y,meta in u['years'].items():
        n=int(meta['rows']);rows.append(dict(source='UCI551',cohort='source_all',state_or_year=y,rows=n,eligible_for_matching=0,not_comparable_rows=n,status='NOT_COMPARABLE',reason=';'.join(MISSING+('outlet_concentration_reference_conditions_and_energy_flow',)),reported_endpoint='NOx concentration mg/m3; reference conditions unresolved'))
    return pd.DataFrame(rows)

def historical_replay(cases,p):
    ref=p['historical_reference'];a=pd.read_csv(ROOT/ref['projection'],float_precision='round_trip')
    b=cases[KEYS+ref['values']];j=a.merge(b,on=KEYS,validate='one_to_one',suffixes=('_archive','_new'))
    if len(j)!=len(a) or len(j)!=len(b) or len(j)!=ref['rows']:raise RuntimeError('Historical reference keys differ')
    g=p['gates']
    for name in ref['values']:
        delta=np.abs(j[name+'_new']-j[name+'_archive'])
        j[name+'_abs_delta']=delta
        atol=g['historical_temperature_atol_K'] if name=='exit_T_K' else g['historical_inventory_atol_mol_kg']
        rtol=0 if name=='exit_T_K' else g['historical_inventory_rtol']
        j[name+'_pass']=delta<=atol+rtol*np.abs(j[name+'_archive'])
    checks=[n+'_pass' for n in ref['values']]
    j['status']=np.where(j[checks].all(axis=1),'PASS','FAIL')
    return j

def run(upstream,out):
    p=protocol();ct,q,m,r,n=load_upstream(upstream,p);g=p['grid'];out=Path(out);out.mkdir(parents=True,exist_ok=True)
    primaries=[];stages=[];cases=[]
    for pressure,h,phi in itertools.product(g['p_bar'],g['h2_vol_pct'],g['phi_primary']):
        key=dict(p_bar=pressure,h2_vol_pct=h,phi_primary=phi)
        unburnt=m.make_unburnt(h,phi,g['T_in_K'],pressure*1e5)
        lhv,hhv=heating_values(ct,h/100)
        psr,info=r.psr_audit(h,phi,g['psr_actual_ms'],'actual_inventory',g['T_in_K'],pressure)
        if info['extinguished']:raise RuntimeError('Primary PSR below criterion')
        _,_,_,_,end=n._pfr_trace(psr,g['pfr_ms']*1e-3);primary=q.copy_state(end)
        mdot=info['mdot_in_kg_s'];fuel_y=float(unburnt['CH4'].Y[0]+unburnt['H2'].Y[0]);fuel=mdot*fuel_y
        # Independent mole-stoichiometric reconstruction of fuel mass fraction.
        x=h/100;mf=(1-x)*unburnt['CH4'].molecular_weights[0]+x*unburnt['H2'].molecular_weights[0]
        o2_stoich=2*(1-x)+.5*x
        ma=o2_stoich/phi*(unburnt['O2'].molecular_weights[0]+.79/.21*unburnt['N2'].molecular_weights[0])
        np.testing.assert_allclose(fuel_y,mf/(mf+ma),rtol=p['gates']['fuel_stoichiometric_mass_relative'],atol=0)
        el=q.element_vector(unburnt)
        eerr=abs(primary.enthalpy_mass-unburnt.enthalpy_mass)/max(abs(unburnt.enthalpy_mass),1e5)
        if eerr>p['gates']['primary_enthalpy_scaled']:raise RuntimeError('Primary energy closure')
        primaries.append(dict(**key,primary_id=primary_id(key),T_in_K=g['T_in_K'],P_in_Pa=pressure*1e5,h2_fuel_mole_fraction=x,ch4_fuel_mole_fraction=1-x,
           psr_actual_ms=info['actual_inventory_ms'],psr_nominal_ms=info['nominal_inlet_ms'],pfr_ms=g['pfr_ms'],
           mass_flow_kg_s=mdot,psr_out_mass_flow_kg_s=info['mdot_out_kg_s'],fuel_mass_fraction=fuel_y,fuel_mass_flow_kg_s=fuel,
           primary_air_mass_flow_kg_s=mdot-fuel,fuel_lhv_J_kg=lhv,fuel_hhv_J_kg=hhv,primary_enthalpy_scaled=eerr,
           psr_mass_drift_fraction=info['mass_drift_fraction'],psr_flow_imbalance_fraction=info['flow_imbalance_fraction'],
           T_psr_K=info['T_psr_K'],T_primary_K=float(primary.T),source_commit=p['upstream_commit'],mechanism_sha256=p['mechanism']['sha256']))
        primaryrow=stage_record(primary,q,dict(**key,air_mass_per_primary=0.,specific_UA_W_per_kg_K=np.nan,quench_ms=np.nan),'primary_pfr_exit',mdot,fuel,lhv,hhv,0.,el,p)
        stages.append(primaryrow)
        for a in g['air_mass_per_primary']:
            mixed,mi=q.frozen_mix(primary,a,g['T_air_K'])
            mixel=(el+a*q.element_vector(q.air_state(primary,g['T_air_K'])))/(1+a)
            mixrow=stage_record(mixed,q,dict(**key,air_mass_per_primary=a,specific_UA_W_per_kg_K=np.nan,quench_ms=np.nan),'frozen_mix',mdot,fuel,lhv,hhv,a,mixel,p)
            np.testing.assert_allclose(mixrow['NO_mol_s']+mixrow['NO2_mol_s'],primaryrow['NO_mol_s']+primaryrow['NO2_mol_s'],rtol=1e-10,atol=1e-15)
            stages.append(mixrow)
            for ua in g['specific_UA_W_per_kg_K']:
                for time,final,cl in q.cool_parcel(mixed,ua,g['quench_ms'],g['T_sink_K'],g['quadrature_samples_per_interval']):
                    k=dict(**key,air_mass_per_primary=a,specific_UA_W_per_kg_K=ua,quench_ms=time)
                    s=stage_record(final,q,k,'parcel_exit',mdot,fuel,lhv,hhv,a,mixel,p);stages.append(s)
                    cases.append(dict(**k,scenario_id=s['stage_id'],primary_id=s['primary_id'],exit_T_K=s['T_K'],**{'exit_'+sp+'_mol_per_kg_primary':s[sp+'_mol_per_kg_primary'] for sp in SPECIES},
                       nox_lb_mmbtu_lhv=s['nox_lb_mmbtu_lhv'],nox_lb_mmbtu_hhv=s['nox_lb_mmbtu_hhv'],
                       primary_nox_lb_mmbtu_hhv=primaryrow['nox_lb_mmbtu_hhv'],mixed_nox_lb_mmbtu_hhv=mixrow['nox_lb_mmbtu_hhv'],
                       **mi,**cl,numerical_status='PASS',field_status='NOT_COMPARABLE',
                       pressure_domain='EXTRAPOLATIVE_20_BAR' if pressure==20 else 'LOWER_PRESSURE_MODEL_ONLY'))
        print(f'Completed {key}',flush=True)
    c=pd.DataFrame(cases);s=pd.DataFrame(stages);pr=pd.DataFrame(primaries)
    replay=historical_replay(c,p);field=field_readiness(p)
    summary=c.groupby(['p_bar','h2_vol_pct']).agg(rows=('exit_T_K','size'),min_hhv=('nox_lb_mmbtu_hhv','min'),median_hhv=('nox_lb_mmbtu_hhv','median'),max_hhv=('nox_lb_mmbtu_hhv','max'),min_lhv=('nox_lb_mmbtu_lhv','min'),max_lhv=('nox_lb_mmbtu_lhv','max')).reset_index()
    match=[k for k in KEYS if k!='h2_vol_pct'];pairs=c[c.h2_vol_pct==0].merge(c[c.h2_vol_pct==30],on=match,validate='one_to_one',suffixes=('_CH4','_H30'))
    pairs=pairs[match+['nox_lb_mmbtu_hhv_CH4','nox_lb_mmbtu_hhv_H30']].copy();pairs['H30_to_CH4_HHV_ratio']=pairs.nox_lb_mmbtu_hhv_H30/pairs.nox_lb_mmbtu_hhv_CH4
    for name,df in [('primaries',pr),('stage_rates',s),('cases',c),('historical_replay',replay),('field_readiness',field),('summary',summary),('hydrogen_pairs',pairs)]:df.to_csv(out/(name+'.csv'),index=False)
    manifest=dict(protocol=p['protocol'],protocol_sha256=digest(PROTOCOL),upstream_commit=p['upstream_commit'],upstream_files_sha256=p['upstream_files_sha256'],mechanism=p['mechanism'],reference=p['historical_reference'],
       stage_rows=len(s),primary_rows=len(pr),scenario_rows=len(c),historical_pass=int((replay.status=='PASS').sum()),hydrogen_pairs=len(pairs),field_rows=int(field.rows.sum()),field_comparable_rows=int(field.eligible_for_matching.sum()),kind='SYNTHETIC_FORWARD_NOT_FIELD_VALIDATED')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(summary.to_string(index=False));print(json.dumps(manifest,indent=2))
    if len(c)!=324 or len(s)!=372 or len(pr)!=12 or len(pairs)!=162 or not (replay.status=='PASS').all():raise RuntimeError('Incomplete or failed historical replay')

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--upstream',required=True);a.add_argument('--output',default=str(ROOT/'results/v0.9-bridge'));args=a.parse_args();run(args.upstream,args.output)
