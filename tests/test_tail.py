import numpy as np
import pandas as pd
import pytest
from deterministic_tree import IntegerTree,integer_features,round_div,Y_SCALE
from tail_transfer import order_stat,intervals,decision,classifier,region_metrics,protocol
from study import ROOT

def fixture():
    rng=np.random.default_rng(42);n=400;l=rng.uniform(30,200,n);h=l*rng.uniform(7,12,n)
    return pd.DataFrame(dict(load=l,heat=h,unit_type=np.where(l>100,'Combined cycle','Combustion turbine'),actual=np.round(.01+.1*(l<60)+rng.uniform(0,.01,n),3)))
def test_integer_rounding():
    assert [round_div(x,2) for x in [-5,-3,-1,1,3,5]]==[-3,-2,-1,1,2,3]
def test_reorder_same_tree_and_exact_predictions():
    d=fixture();m=IntegerTree().fit(d);rev=IntegerTree().fit(d.sample(frac=1,random_state=3))
    assert m.trees==rev.trees
    np.testing.assert_array_equal(m.predict_ticks(d),rev.predict_ticks(d))
    assert np.allclose(m.predict(d)*Y_SCALE,m.predict_ticks(d))
def test_no_label_use_and_cap():
    d=fixture();m=IntegerTree().fit(d);a=d.iloc[:4].copy();a.load=[1e-8,1e9,200,30]
    p=m.predict_ticks(a);a.actual=9999
    np.testing.assert_array_equal(p,m.predict_ticks(a.drop(columns='actual')))
    assert (p>=0).all() and (p<=m.cap).all()
def test_tree_learns_structure():
    d=fixture();m=IntegerTree().fit(d)
    assert np.mean((m.predict(d)-d.actual)**2)<.5*np.mean((d.actual.mean()-d.actual)**2)
def test_order_stat_small_sample():
    assert order_stat(range(1,101),.05)==96
    assert np.isinf(order_stat([1,2],.05))
def test_tail_conditioned_upper_not_smaller():
    y=np.r_[np.zeros(900),np.full(100,.5)];p=np.full(1000,.03)
    q=intervals(y,p,.4);assert q['tail_guard'][1]>=q['asymmetric90'][1]
    assert q['tail_guard'][1]>=.46
    with pytest.raises(ValueError):intervals(y[:900],p[:900],.4)
def test_alert_abstain_low():
    hi=np.array([.01,.04,.01,.04]);sc=np.array([.1,.1,.9,.9]);a=np.array([1,1,1,0],bool)
    np.testing.assert_array_equal(decision(hi,sc,.5,.03,a,'tail_guard'),['low_risk','alert','alert','abstain'])
    np.testing.assert_array_equal(decision(hi,sc,.5,.03,a,'asymmetric90'),['low_risk','alert','low_risk','abstain'])
def test_classifier_frozen_threshold_historical_recall():
    d=fixture();s,c,r=classifier(d,d,.09)
    p=s(d);d.actual=900
    np.testing.assert_array_equal(p,s(d.drop(columns='actual')))
    assert 0<=c<=1 and r>=.95
def test_gate_denominator_abstained_high_is_not_false_low():
    d=pd.DataFrame(dict(actual=[.2,.2,.2,.01],predicted=[.01,.05,.01,.01],lower=[0,0,0,0],upper=[.03,.22,.03,.03],train_p90=[.1]*4,decision=['low_risk','alert','abstain','low_risk']))
    r=region_metrics(d);assert r['false_reassurance_rate_all_high']==1/3 and r['supported_high_alert_recall']==.5 and r['high_abstain_n']==1
def test_frozen_protocol():
    r,h=protocol(ROOT);assert r['unseen_states']==['CT','RI'] and len(h)==64
