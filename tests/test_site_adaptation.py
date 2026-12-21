import numpy as np
import pandas as pd
import pytest
from site_adaptation import Adapter,windows,local_radii,LocalSupport,warning_frame,read_protocol,KEY
from study import ROOT
def fixture():
    rng=np.random.default_rng(42);n=300;l=rng.uniform(30,200,n);h=l*rng.uniform(7,12,n)
    return pd.DataFrame(dict(state='CT',facility='CT:1',unit='1',unit_type='Combustion turbine',date=pd.date_range('2024-01-01',periods=n,freq='h'),hour=np.arange(n)%24,load=l,heat=h,global_prediction=.04+(.01*l/200),actual=.09+.01*l/200))
def test_fixed_windows():
    d=fixture();d.date=pd.date_range('2024-01-01',periods=len(d),freq='D')
    for budget in (7,30,90):
        a,c,t=windows(d,budget);assert len(a)==budget and a.date.max()<c.date.min() and c.date.max()<t.date.min()
def test_adaptation_fallback():
    a=fixture().iloc[:99];m=Adapter().fit(a,.04,.2,'offset');assert not m.adapted
    np.testing.assert_array_equal(m.predict(a.drop(columns='actual')),a.global_prediction)
def test_offset_improves_same_regime():
    d=fixture();m=Adapter().fit(d,.04,.2,'offset');assert m.adapted
    assert np.mean((m.predict(d)-d.actual)**2)<np.mean((d.global_prediction-d.actual)**2)
def test_no_label_use_and_cap():
    d=fixture();m=Adapter().fit(d,.04,.2,'affine');p=m.predict(d);d.actual=9999
    np.testing.assert_array_equal(m.predict(d.drop(columns='actual')),p);assert (p<=m.cap).all() and (p>=0).all()
def test_late_fit_guard():
    d=fixture();d.date=pd.Timestamp('2024-07-01')
    with pytest.raises(ValueError):Adapter().fit(d,.04,.2,'offset')
def test_insufficient_tail_calibration():
    y=np.r_[np.zeros(99),.2];p=np.full(100,.05);s,t,h=local_radii(y,p,.1);assert s is not None and t is None and h==1
    s,t,h=local_radii(np.full(200,.2),np.full(200,.05),.1);assert t is not None and t[1]>=.15-1e-12
def test_support_no_type_or_calibration():
    d=fixture();c=d.copy();c.date+=pd.Timedelta(days=100)
    s=LocalSupport().fit(d,c.iloc[:99]);assert not s.predict(c)[0].any()
    s=LocalSupport().fit(d,c);assert s.predict(c)[0].mean()>=.9
    c.unit_type='Combined cycle';assert not s.predict(c)[0].any()
def test_inadequate_interval_abstains():
    t=fixture().iloc[:4];p=t.global_prediction.to_numpy();a=warning_frame(t,7,'site_tail_local_support',p,None,np.ones(4,bool),.074,100,0,100)
    assert a.decision.eq('abstain').all() and a.upper.isna().all()
def test_frozen_protocol():
    r,h=read_protocol(ROOT);assert r['primary']['budget']==90 and len(h)==64
