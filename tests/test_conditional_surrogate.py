import copy,math
import numpy as np
import pandas as pd
import pytest
from generate_v10 import protocol,KEYS
from conditional_surrogate import Surrogate,Tensor,PRIMARY,METHODS,calibrate,fuel_factor,ood

@pytest.fixture(scope='module')
def model():return Surrogate(protocol())

def test_exact_training_grid(model):
    for r in model.train.to_dict('records'):
        x=model.predict(model.context({k:r[k] for k in KEYS}))
        for method in METHODS:assert x[method]==pytest.approx(r['nox_lb_mmbtu_hhv'],rel=1e-10)

def point(model):return model.context(dict(p_bar=9,h2_vol_pct=15,phi_primary=.52,air_mass_per_primary=.3,specific_UA_W_per_kg_K=110000,quench_ms=7))

def test_label_invariance(model):
    x=point(model);a=model.predict(x);b=model.predict(x|{'actual':999,'nox_lb_mmbtu_hhv':0})
    assert a==b
    assert a[PRIMARY]>0

def test_missing_context_and_domain(model):
    for k in list(model.p['fixed_context'])+KEYS:
        x=point(model);x.pop(k);r=model.predict(x)
        assert r['status']=='NOT_COMPARABLE' and PRIMARY not in r
    assert len(ood(model))==12

def test_mechanism_domain(model):
    x=point(model);a=model.predict(x,.2);b=model.predict(x|{'air_mass_per_primary':.1},.2)
    assert a['mechanism_status']=='ARCHIVE_ENVELOPE_ONLY'
    assert a['mechanism_lower']<=a['interval_lower']<=a[PRIMARY]<=a['interval_upper']<=a['mechanism_upper']
    assert b['mechanism_status']=='NO_MECHANISM_ENVELOPE' and math.isnan(b['mechanism_lower'])

def test_tensor_interpolation_no_extrapolation():
    d=pd.DataFrame({'a':[0,0,1,1],'b':[0,2,0,2],'v':[0,2,1,3]})
    t=Tensor(d,['a','b'],{'a':[0,1],'b':[0,2]},'v')
    assert t({'a':.4,'b':1.2})==pytest.approx(1.6)
    with pytest.raises(ValueError):t({'a':2,'b':1})

def test_group_calibration_no_test_leakage():
    rows=[dict(split='calibration',group_id=f'g{i}',nox_lb_mmbtu_hhv=math.exp(i/100),physics_inventory_log=1.) for i in range(12) for _ in range(6)]
    d=pd.DataFrame(rows);q,k,s=calibrate(d)
    assert k==11 and len(s)==12 and q==pytest.approx(.10)
    with pytest.raises(AssertionError):calibrate(d.assign(split='test'))

def test_fuel_basis(model):
    c=model.p['mass_constants'];assert fuel_factor(0,.5,c)>0
    assert fuel_factor(0,.5,c)<fuel_factor(0,.45,c)
    import cantera as ct
    from physical_bridge import heating_values
    for h in (0,15,30):
        x=h/100;gas=ct.Solution('gri30.yaml');gas.TP=700,1e6;gas.set_equivalence_ratio(.52,{'CH4':1-x,'H2':x},{'O2':.21,'N2':.79});y=gas['CH4'].Y[0]+gas['H2'].Y[0]
        _,hhv=heating_values(ct,x)
        assert fuel_factor(h,.52,c)==pytest.approx(c['NO2_kg_mol']*c['J_MMBtu']/(c['kg_lb']*y*hhv),rel=1e-10)

def test_protocol_separation(model):
    from pathlib import Path
    from generate_v10 import ROOT
    d=pd.read_csv(ROOT/model.p['design']['path'])
    assert len(d)==160 and d.case_id.is_unique
    assert set(d[d.split=='calibration'].group_id).isdisjoint(d[d.split=='test'].group_id)
    assert set(map(tuple,model.train[KEYS[:3]].to_numpy())).isdisjoint(map(tuple,d[KEYS[:3]].to_numpy()))
