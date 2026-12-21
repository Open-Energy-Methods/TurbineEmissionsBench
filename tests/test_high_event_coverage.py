import numpy as np
import pandas as pd
from high_event_coverage import HighSupport,promote,protocol,ROOT
def fixture():
    rng=np.random.default_rng(42)
    def rows(n,typ,date):
        load=rng.uniform(40,100,n)
        return pd.DataFrame(dict(unit_type=typ,date=pd.Timestamp(date),load=load,heat=load*rng.uniform(8,10,n),actual=.09))
    fit=pd.concat([rows(50,'Combined cycle','2024-01-15'),rows(50,'Combustion turbine','2024-01-15')],ignore_index=True)
    cal=pd.concat([rows(40,'Combined cycle','2024-05-15'),rows(1,'Combustion turbine','2024-05-15')],ignore_index=True)
    return fit,cal
def test_support_qualification_and_no_label_inference():
    fit,cal=fixture();s=HighSupport().fit(fit,cal)
    assert set(s.refs)=={'Combined cycle'}
    d,c90,c95,o,ho=s.predict(cal.drop(columns='actual'))
    assert np.isfinite(d[:40]).all() and np.isinf(d[-1])
    assert np.all(c90[:40]<=c95[:40]) and np.isnan(c90[-1])
    for a,b in zip(s.predict(cal.drop(columns='actual')),s.predict(cal.assign(actual=0))):
        np.testing.assert_array_equal(a,b)
def test_alert_only_and_nested_policies():
    base=['alert','low_risk','abstain','abstain','abstain','abstain']
    score=np.array([0,1,1,1,1,0]);cutoff=np.full(6,.5)
    qual=np.array([True,True,True,True,False,True]);dist=np.array([0,0,.8,1.2,0,0])
    x=promote(base,score,cutoff,qual,dist,np.ones(6))
    y=promote(base,score,cutoff,qual,dist,np.ones(6)*1.3)
    z=promote(base,score,cutoff,qual,dist,np.ones(6),True)
    np.testing.assert_array_equal(x,['alert','low_risk','alert','abstain','abstain','abstain'])
    np.testing.assert_array_equal(y,z)
def test_temporal_guard():
    fit,cal=fixture()
    for a,b in [(fit.assign(date=pd.Timestamp('2024-04-01')),cal),(fit,cal.assign(date=pd.Timestamp('2024-07-01')))]:
        try:HighSupport().fit(a,b)
        except ValueError:pass
        else:raise AssertionError('late rows accepted')
def test_protocol_primary():
    p,_=protocol(ROOT);assert p['primary']=='high_support90' and p['reference_policy']=='tail_hierarchical'
