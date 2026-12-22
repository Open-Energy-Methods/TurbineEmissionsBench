"""Recompute laboratory endpoint and group metrics without using the generator."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from external_jsr import protocol

def audit(output):
    p,d=protocol();out=Path(output)
    a=pd.read_csv(out/'direct.csv');b=pd.read_csv(out/'comparison.csv');m=pd.read_csv(out/'metrics.csv')
    assert len(a)==390 and len(b)==78 and len(m)==6
    assert not a.duplicated(['case_id','mechanism','scenario']).any()
    assert set(a.case_id)==set(d.case_id) and (a.groupby(['case_id','mechanism']).size()==5).all()
    assert set(a.scenario)=={'nominal','T_minus20','T_plus20','tau_minus10pct','tau_plus10pct'}
    assert set(a.mechanism)=={'GRI30','CRECK159'}
    wet=a.NO_wet_x+a.NO2_wet_x
    np.testing.assert_allclose(a.predicted_nox_ppmvd,1e6*wet/(1-a.H2O_wet_x),rtol=1e-10,atol=1e-10)
    np.testing.assert_allclose(a.predicted_nox_ppmvd15,a.predicted_nox_ppmvd*5.9/(20.9-a.predicted_o2_dry_pct),rtol=1e-10,atol=1e-10)
    for k in ['species_balance_abs','element_balance_abs','residence_relative']:
        assert a[k].between(0,p['gates'][k]).all()
    assert a.flow_relative.between(0,p['gates']['residence_relative']).all()
    assert (a.refinement_abs_ppm<=p['gates']['refinement_nox_ppmvd15_abs']+p['gates']['refinement_nox_ppmvd15_rel']*a.predicted_nox_ppmvd15).all()
    np.testing.assert_allclose(a.actual_residence_ms,a.residence_ms,atol=1e-10,rtol=1e-10)
    nominal=a[a.scenario=='nominal'].merge(d,on=['case_id','series','phi','pressure_Pa','h2_vol_pct','reactor_T_K','residence_ms'],validate='many_to_one')
    assert len(nominal)==78
    ref=nominal.merge(b,on=['case_id','mechanism'],suffixes=('_direct','_reported'),validate='one_to_one')
    for k in ('predicted_nox_ppmvd15','measured_nox_ppmvd15','predicted_o2_dry_pct'):
        np.testing.assert_allclose(ref[k+'_direct'],ref[k+'_reported'])
    err=ref.predicted_nox_ppmvd15_direct-ref.measured_nox_ppmvd15_direct
    np.testing.assert_allclose(err,ref.error_ppm,atol=1e-10)
    assert (ref.measured_nox_ppmvd15_direct>0).all()
    for (mech,series),z in nominal.groupby(['mechanism','series']):
        row=m[(m.mechanism==mech)&(m.series==series)].iloc[0]
        errors=z.predicted_nox_ppmvd15-z.measured_nox_ppmvd15
        count=int((errors.abs()<=1.).sum())
        assert row.n==len(z) and row.within_1ppm_count==count
        assert row.descriptive_gate==('PASS' if count/len(z)>=.8 else 'FAIL')
        for k,v in [('mae_ppm',errors.abs().mean()),('rmse_ppm',np.sqrt((errors**2).mean())),('bias_ppm',errors.mean()),('median_ape_pct',(100*errors.abs()/z.measured_nox_ppmvd15).median())]:
            np.testing.assert_allclose(row[k],v,rtol=1e-10,atol=1e-10)
    receipt={'status':'PASS','direct_rows':len(a),'comparison_rows':len(b),'series_mechanism_metric_rows':len(m),'experimental_accuracy_passes':int((m.descriptive_gate=='PASS').sum()),'experimental_accuracy_failures':int((m.descriptive_gate=='FAIL').sum()),'full_turbine_qualification':False}
    (out/'audit.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt,indent=2))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--output',default='results/v0.11-jsr');audit(a.parse_args().output)
