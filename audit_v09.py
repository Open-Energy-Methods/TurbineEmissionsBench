"""Independent output-level balances, reference recheck and synthetic/field separation."""
import argparse,json,itertools
from pathlib import Path
import numpy as np
import pandas as pd
from physical_bridge import ROOT,protocol,digest,KEYS,SPECIES,historical_replay,field_readiness

def audit(out):
    out=Path(out);p=protocol();g=p['gates'];read=lambda f:pd.read_csv(out/(f+'.csv'),float_precision='round_trip')
    c=read('cases');s=read('stage_rates');pr=read('primaries');f=read('field_readiness');r=read('historical_replay');h=read('hydrogen_pairs')
    assert len(c)==324 and len(s)==372 and len(pr)==12 and len(h)==162
    assert not c.duplicated(KEYS).any() and not s.duplicated(KEYS+['stage']).any() and not pr.duplicated(KEYS[:3]).any()
    assert c.scenario_id.is_unique and s.stage_id.is_unique and pr.primary_id.is_unique
    assert set(c.scenario_id)==set(s.loc[s.stage=='parcel_exit','stage_id']) and set(s.primary_id)==set(pr.primary_id)
    assert s.stage.value_counts().to_dict()=={'parcel_exit':324,'frozen_mix':36,'primary_pfr_exit':12}
    assert set(map(tuple,c[KEYS].to_numpy()))==set(itertools.product(*(p['grid'][k] for k in KEYS)))
    assert (c.numerical_status=='PASS').all()
    def close(a,b,rtol=1e-10,atol=1e-12):
        np.testing.assert_allclose(a,b,rtol=rtol,atol=atol)
    # Independent rate reconstruction with actual mechanism molar weights, mass fractions and flows.
    assert (s[['mass_flow_kg_s','fuel_mass_flow_kg_s','fuel_lhv_J_kg','fuel_hhv_J_kg','total_mol_s']]>0).all().all()
    assert (s.fuel_hhv_J_kg>s.fuel_lhv_J_kg).all()
    close(s.mass_flow_kg_s,s.primary_mass_flow_kg_s*(1+s.air_mass_per_primary))
    close(s.total_mol_s,s.mass_flow_kg_s*1000/s.mean_molecular_weight_kg_kmol)
    for sp in SPECIES:
        assert (s[sp+'_wet_x'].between(0,1)&s[sp+'_mass_fraction'].between(0,1)).all()
        close(s[sp+'_mol_s'],s[sp+'_wet_x']*s.total_mol_s,atol=1e-15)
        close(s[sp+'_mol_s'],s[sp+'_mol_per_kg_primary']*s.primary_mass_flow_kg_s,atol=1e-15)
        close(s[sp+'_kg_s'],s[sp+'_mass_fraction']*s.mass_flow_kg_s,atol=1e-15)
        close(s[sp+'_kg_s'],s[sp+'_mol_s']*s[sp+'_mw_kg_mol'],atol=1e-15)
    n=(s.NO_mol_s+s.NO2_mol_s)*s.NO2_mw_kg_mol
    close(s.nox_kg_s,n,atol=1e-15)
    for basis in ('hhv','lhv'):
        power=s.fuel_mass_flow_kg_s*s['fuel_'+basis+'_J_kg']
        close(s['fuel_energy_W_'+basis],power)
        # 1.05505585262 GJ/MMBtu; 0.45359237 kg/lb
        close(s['nox_lb_mmbtu_'+basis],n/power*(1.05505585262e9/.45359237))
    close(s.nox_lb_mmbtu_hhv/s.nox_lb_mmbtu_lhv,s.fuel_lhv_J_kg/s.fuel_hhv_J_kg)
    j=s.merge(pr,on=['primary_id']+KEYS[:3],validate='many_to_one',suffixes=('_stage','_primary'))
    assert len(j)==372
    for k in ('fuel_mass_flow_kg_s','fuel_lhv_J_kg','fuel_hhv_J_kg'):close(j[k+'_stage'],j[k+'_primary'])
    close(j.primary_mass_flow_kg_s,j.mass_flow_kg_s_primary)
    assert (s.element_residual<=g['element_mass_fraction_absolute']).all()
    assert pr.psr_actual_ms.between(2*(1-1e-5),2*(1+1e-5)).all()
    assert (pr.primary_enthalpy_scaled<=g['primary_enthalpy_scaled']).all()
    close(pr.mass_flow_kg_s,pr.psr_out_mass_flow_kg_s)
    close(pr.mass_flow_kg_s,pr.fuel_mass_flow_kg_s+pr.primary_air_mass_flow_kg_s)
    close(pr.fuel_mass_flow_kg_s,pr.fuel_mass_fraction*pr.mass_flow_kg_s)
    close(pr.h2_fuel_mole_fraction+pr.ch4_fuel_mole_fraction,1)
    for col in ('mass_residual','element_residual','pressure_residual'):
        assert (c[col].abs()<=g['mass_relative']).all(),col
    for col in ('mix_element_residual','mix_enthalpy_residual_scaled','mix_species_residual'):
        assert (c[col].abs()<=g['mix_scaled']).all(),col
    assert (c.energy_residual_scaled<=g['parcel_energy_scaled']).all()
    # Frozen dilution adds mass but not pollutant inventory nor fuel energy.
    close(c.primary_nox_lb_mmbtu_hhv,c.mixed_nox_lb_mmbtu_hhv,atol=1e-12)
    z=c.merge(s[s.stage=='parcel_exit'],on=KEYS,validate='one_to_one',suffixes=('_case','_stage'))
    assert len(z)==324
    for b in ('lhv','hhv'):close(z['nox_lb_mmbtu_'+b+'_case'],z['nox_lb_mmbtu_'+b+'_stage'])
    for sp in SPECIES:close(z['exit_'+sp+'_mol_per_kg_primary'],z[sp+'_mol_per_kg_primary'],atol=1e-15)
    close(z.exit_T_K,z.T_K)
    re=historical_replay(c,p)
    pd.testing.assert_frame_equal(r,re,check_dtype=False,rtol=1e-10,atol=1e-12)
    assert (r.status=='PASS').all()
    pd.testing.assert_frame_equal(f,field_readiness(p),check_dtype=False)
    assert (f.eligible_for_matching==0).all() and f.not_comparable_rows.sum()==f.rows.sum()
    assert (s.kind=='SYNTHETIC_FORWARD').all() and (s.field_status=='NOT_COMPARABLE').all() and (c.field_status=='NOT_COMPARABLE').all()
    assert (s.reporting=='NO2_EQUIVALENT').all() and (s.mole_basis=='WET_MOLE_FRACTION').all()
    match=[k for k in KEYS if k!='h2_vol_pct']
    for blend,label in [(0,'CH4'),(30,'H30')]:
        u=h.merge(c[c.h2_vol_pct==blend][match+['nox_lb_mmbtu_hhv']],on=match,validate='one_to_one')
        close(u['nox_lb_mmbtu_hhv_'+label],u.nox_lb_mmbtu_hhv)
    close(h.H30_to_CH4_HHV_ratio,h.nox_lb_mmbtu_hhv_H30/h.nox_lb_mmbtu_hhv_CH4)
    summary=c.groupby(['p_bar','h2_vol_pct']).agg(rows=('exit_T_K','size'),min_hhv=('nox_lb_mmbtu_hhv','min'),median_hhv=('nox_lb_mmbtu_hhv','median'),max_hhv=('nox_lb_mmbtu_hhv','max'),min_lhv=('nox_lb_mmbtu_lhv','min'),max_lhv=('nox_lb_mmbtu_lhv','max')).reset_index()
    pd.testing.assert_frame_equal(summary,read('summary'),check_dtype=False,rtol=1e-10,atol=1e-12)
    result=dict(status='pass',scenario_rows=len(c),stage_rows=len(s),primary_rows=len(pr),historical_checks=len(r)*len(p['historical_reference']['values']),
       historical_pass_rows=int((r.status=='PASS').sum()),no_field_predictions=True,field_not_comparable_rows=int(f.rows.sum()),
       max_element_residual=float(s.element_residual.max()),max_parcel_energy_scaled=float(c.energy_residual_scaled.max()),
       max_historical_temperature_delta_K=float(r.exit_T_K_abs_delta.max()),max_historical_inventory_abs_delta={sp:float(r['exit_'+sp+'_mol_per_kg_primary_abs_delta'].max()) for sp in SPECIES},
       max_frozen_mix_rate_delta=float((c.primary_nox_lb_mmbtu_hhv-c.mixed_nox_lb_mmbtu_hhv).abs().max()))
    (out/'audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
    return result
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--output',default=str(ROOT/'results/v0.9-bridge'));audit(a.parse_args().output)
