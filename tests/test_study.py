from study import *
import pytest
@pytest.fixture(scope='module')
def d():return load_source(ROOT/'data/uci551_original.zip',ROOT/'data/source_manifest.json')
def test_source_count(d):assert len(d)==36733 and d.groupby('year').size().to_dict()==YEARS
def test_source_row_order(d):
    for y,g in d.groupby('year'):assert np.array_equal(g.source_row,np.arange(1,YEARS[y]+1))
def test_hash(tmp_path):
    p=tmp_path/'wrong.zip';p.write_bytes(b'bad')
    with pytest.raises(ValueError,match='SHA-256'):load_source(p,ROOT/'data/source_manifest.json')
def test_no_target_or_time_leakage(d):
    x=features(d);assert tuple(x.columns)==FEATURES and not set(x)&{'CO','NOX','year','source_row','CDP','GTEP'}
    z=d.copy();z['CO']=99999;z['NOX']=99999;z['CDP']=-1;z['GTEP']=-1
    pd.testing.assert_frame_equal(x,features(z))
def test_finite(d):assert np.isfinite(features(d).to_numpy()).all()
def test_throughput_formula(d):
    x=features(d).iloc[0];r=d.iloc[0];assert x.throughput_proxy==pytest.approx((r.AP-r.AFDP)*100/101325*np.sqrt(288.15/(r.AT+273.15)))
def test_temporal_split(d):
    a=d.year<=2013;b=~a;validate_split(d,a,b);assert (a.sum(),b.sum())==(22191,14542)
    with pytest.raises(ValueError):validate_split(d,b,a)
    with pytest.raises(ValueError):validate_split(d,a,a)
def test_baseline():
    p,n=fit_predict('mean',pd.DataFrame({'a':[1.,2.,3.]}),[2.,3.,7.],pd.DataFrame({'a':[100.,200.]}));assert list(p)==[4.,4.] and n==0
def test_tail_metrics():
    s=score([1,2,3,4],[1,3,2,4],3);assert (s['tp'],s['fp'],s['fn'],s['tn'])==(1,1,1,1);assert s['tail_recall']==s['tail_precision']==.5;assert s['rmse']==pytest.approx(np.sqrt(.5))
def test_no_tail():assert score([1,2],[1,2],3)['tail_recall'] is None
def test_support():
    assert support(pd.DataFrame({'x':[0,1]}),pd.DataFrame({'x':[-1,0,1,2]})).x.tolist()==[True,False,False,True]
def test_block_indices():
    a=block_indices(97,16,np.random.default_rng(551));assert len(a)==97 and a.min()>=0 and a.max()<97;assert np.all(np.diff(a[:16])==1)
    with pytest.raises(ValueError):block_indices(3,4,np.random.default_rng(1))
def test_output_rows_and_metrics(d):
    p=pd.read_csv(ROOT/'results/holdout_predictions.csv');assert len(p)==2*14542 and not p.duplicated(['year','source_row','target']).any()
    assert set(p.year)=={2014,2015}
    m=pd.read_csv(ROOT/'results/metrics.csv')
    for t,g in p.groupby('target'):
        assert np.allclose(g.actual,d.loc[d.year>=2014,t].to_numpy())
        assert g.train_p90.nunique()==1 and g.train_p90.iloc[0]==pytest.approx(d.loc[d.year<=2013,t].quantile(.9))
        for n in MODELS:
            s=score(g.actual,g[n],g.train_p90.iloc[0]);r=m[(m.target==t)&(m.split=='final')&(m.year=='pooled')&(m.model==n)].iloc[0];assert s['rmse']==pytest.approx(r.rmse) and s['n']==14542
def test_block_delta():
    d=pd.DataFrame({'year':[2014]*20+[2015]*20,'actual':np.ones(40),'ridge':np.ones(40)*2,'hist_gradient_boosting':np.ones(40)*3})
    r=paired_block(d,5,20);assert r['delta_rmse_p025']==r['delta_rmse_p975']==1.
