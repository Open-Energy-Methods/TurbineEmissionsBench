import math
import os
from pathlib import Path
import numpy as np
import pytest
import physical_bridge as b

def test_zero():
    assert b.nox_rate(0,0,.1,50e6,energy_basis='LHV',reporting=b.REPORT)['nox_lb_mmbtu']==0

def test_known_conversion():
    r=b.nox_rate(.002,.003,.5,50e6,energy_basis='LHV',reporting=b.REPORT)
    assert r['nox_kg_s']==pytest.approx(.005*.046005)
    assert r['fuel_energy_W']==25e6
    assert r['nox_lb_mmbtu']==pytest.approx(.005*.046005/25e6*1.05505585262e9/.45359237)

def test_hhv_lhv_and_scaling():
    a=b.nox_rate(.01,.02,1,50e6,energy_basis='LHV',reporting=b.REPORT)
    c=b.nox_rate(.01,.02,1,55e6,energy_basis='HHV',reporting=b.REPORT)
    d=b.nox_rate(.1,.2,10,50e6,energy_basis='LHV',reporting=b.REPORT)
    assert a['nox_lb_mmbtu']*50/55==pytest.approx(c['nox_lb_mmbtu'])
    assert a['nox_lb_mmbtu']==pytest.approx(d['nox_lb_mmbtu'])

@pytest.mark.parametrize('bad',[(-1,0,1,1),(0,-1,1,1),(0,0,0,1),(0,0,1,0),(math.nan,0,1,1),(0,0,math.inf,1),(None,0,1,1),(0,0,None,1)])
def test_bad_input(bad):
    with pytest.raises(ValueError):b.nox_rate(*bad,energy_basis='HHV',reporting=b.REPORT)

def test_reporting_and_energy_convention():
    for basis,report in [('UNKNOWN',b.REPORT),('HHV','ACTUAL_MASS'),('HHV','')]:
        with pytest.raises(ValueError):b.nox_rate(1,1,1,1,energy_basis=basis,reporting=report)

def test_concentration_and_dilution():
    kw=dict(energy_basis='HHV',reporting=b.REPORT,mole_basis='WET_MOLE_FRACTION')
    a=b.rate_from_wet_moles(1e-4,2e-5,1000,1,55e6,**kw)
    c=b.rate_from_wet_moles(5e-5,1e-5,2000,1,55e6,**kw)
    assert a==pytest.approx(c)
    with pytest.raises(ValueError):b.rate_from_wet_moles(.1,.1,0,1,55e6,**kw)
    with pytest.raises(ValueError):b.rate_from_wet_moles(.7,.5,1000,1,55e6,**kw)
    with pytest.raises(ValueError):b.rate_from_wet_moles(.1,.1,1000,1,55e6,**(kw|{'mole_basis':'DRY_PPM'}))

def test_heating_values():
    import cantera as ct
    ch4=b.heating_values(ct,0);h2=b.heating_values(ct,1);mix=b.heating_values(ct,.3)
    assert ch4[0]==pytest.approx(50.025e6,rel=.001)
    assert ch4[1]==pytest.approx(55.511e6,rel=.001)
    assert h2[0]==pytest.approx(120e6,rel=.005)
    assert h2[1]==pytest.approx(141.8e6,rel=.005)
    # Mass-weighted pure-fuel energies, not volume-weighting.
    gas=ct.Solution('gri30.yaml');gas.TPX=298.15,101325,{'CH4':.7,'H2':.3};w=gas['H2'].Y[0]
    np.testing.assert_allclose(mix,np.array(ch4)*(1-w)+np.array(h2)*w,rtol=1e-10)

def test_field_gate():
    f=b.field_readiness(b.protocol());assert f.rows.sum()==183095
    assert f.eligible_for_matching.sum()==0 and f.not_comparable_rows.sum()==183095
    assert not any('predicted' in c for c in f.columns)

def test_reference_and_upstream_pin():
    p=b.protocol();assert p['historical_reference']['rows']==324
    upstream=os.environ.get('COMBUSTIONBENCH_PATH','upstream')
    ct,q,m,r,n=b.load_upstream(upstream,p)
    assert ct.__version__=='3.2.0'
    assert q.__file__.startswith(str(Path(upstream).resolve()))
