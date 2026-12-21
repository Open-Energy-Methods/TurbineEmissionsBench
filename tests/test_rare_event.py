import numpy as np
import pandas as pd
from rare_event import rare_weights,Point,Risk,RiskHierarchy,recall_cut,warning_cuts,decisions,point_radii,PooledSupport,read_protocol
from study import ROOT
def fixture():
    rng=np.random.default_rng(42);n=600;l=rng.uniform(30,200,n);h=l*rng.uniform(7,12,n)
    return pd.DataFrame(dict(state=np.repeat(['ME','NH'],300),facility=np.repeat(['1','2','3'],200),unit_type=np.where(l>100,'Combined cycle','Combustion turbine'),load=l,heat=h,actual=np.round(.01+.1*(l<75)+rng.uniform(0,.01,n),3)))
def test_weights_normalize_and_tail():
    d=fixture();w,f=rare_weights(d,.074);assert np.isclose(w.mean(),1) and 1<f<=20 and w[d.actual>=.074].mean()>w[d.actual<.074].mean()
def test_point_no_labels_and_bound():
    d=fixture();m=Point().fit(d,'facility_tail_ridge',.074);a=m.predict(d);d.actual=900
    np.testing.assert_array_equal(a,m.predict(d.drop(columns='actual')));assert (a>=0).all() and (a<=m.cap).all()
def test_risk_no_label_or_facility_use():
    d=fixture();m=Risk().fit(d,'facility_tail_logit',.074);a=m.predict(d);d.actual=900;d.facility='unknown'
    np.testing.assert_array_equal(a,m.predict(d.drop(columns='actual')));assert (a>=0).all() and (a<=1).all()
def test_hierarchy_becomes_global_on_unseen_group():
    d=fixture();s=np.linspace(0,1,len(d));m=RiskHierarchy().fit(s,d,s,.074);a=m.predict(d,s);d.facility='new';d.actual=100
    np.testing.assert_array_equal(a,m.predict(d.drop(columns='actual'),s));assert (a>0).all() and (a<1).all()
def test_risk_bin_shrinkage():
    d=fixture();s=np.linspace(0,1,len(d));m=RiskHierarchy().fit(s,d,s,.074)
    for r in m.records:
        if r['level']=='global':assert np.isclose(r['risk'],(r['high']+1)/(r['n']+2))
        if r['level']=='type':assert np.isclose(r['risk'],(r['high']+200*m.global_prob[r['bin']])/(r['n']+200))
def test_cut_calibration_recall_and_small_events():
    s=np.arange(100)/100;h=np.ones(100,bool);c=recall_cut(s,h);assert c==.05 and (s>=c).mean()==.95
    assert recall_cut(s[:29],h[:29]) is None
def test_abstain_gap_and_type_insufficient():
    d=pd.DataFrame({'unit_type':['Combined cycle','Combined cycle','Combined cycle','Combustion turbine','Combined cycle']})
    a,c=decisions(d,np.array([.1,.4,.7,.9,.9]),np.array([1,1,1,1,0],bool),.6,{'Combined cycle':.3,'Combustion turbine':None},True)
    np.testing.assert_array_equal(a,['low_risk','abstain','alert','abstain','abstain'])
def test_hierarchical_cut_never_higher():
    d=fixture();s=np.linspace(0,1,len(d));p,l,_=warning_cuts(d,s,.074);assert all(v<=p for v in l.values() if v is not None)
def test_upper_guard_not_narrower_than_high_residual():
    d=fixture();s=np.full(len(d),.01);q,rad,_=point_radii(d,s,.074)
    assert all(v[1]>=np.quantile(d.actual[d.actual>=.074]-.01,.95) for v in rad.values())
def test_support_unknown_type():
    d=fixture();a=PooledSupport().fit(d,d);ok,_,_=a.predict(d)
    assert ok.mean()>=.9
    d.unit_type='Unknown';ok,ss,cc=a.predict(d);assert not ok.any() and np.isinf(ss).all()
def test_protocol_frozen():
    r,h=read_protocol(ROOT);assert r['new_states']==['MA','VT'] and len(h)==64
