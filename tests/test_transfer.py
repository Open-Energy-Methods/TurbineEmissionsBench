import unittest
import numpy as np
import pandas as pd
from study import ROOT
from transfer import TransferModel,TypeKNN,PartialPool,MODELS,target_cap,radii,thresholds,select,read_protocol,site_ids
from external_benchmark import eligible

def fixture():
    n=240;rng=np.random.default_rng(551);load=rng.uniform(30,200,n);heat=load*rng.uniform(7,12,n)
    return pd.DataFrame(dict(state=['DE']*n,year=[2023]*n,date=[pd.Timestamp('2023-02-01')]*n,facility=['1']*120+['2']*120,unit_type=['Combustion turbine']*120+['Combined cycle']*120,load=load,heat=heat,actual=rng.uniform(0,.1,n)))
class TestTransfer(unittest.TestCase):
    def test_protocol(self):
        r,s=read_protocol(ROOT);self.assertEqual(len(s),64);self.assertEqual(r['new_holdout'].split()[0],'ME')
    def test_training_guard(self):
        d=fixture();d.state='NH'
        with self.assertRaises(ValueError):TransferModel().fit(d,'mean')
    def test_bounded_extreme_prediction(self):
        d=fixture();z=d.iloc[:2].copy();z.state='NH';z.load=[1e-8,1e9];z.heat=[1e9,1e-8];z=z.drop(columns='actual')
        for name in ('bounded_ridge','bounded_hgb','partial_pool_ridge'):
            m=TransferModel().fit(d,name);p=m.predict(z);self.assertTrue(np.isfinite(p).all());self.assertTrue((p>=0).all());self.assertTrue((p<=target_cap(d)).all())
    def test_no_test_label_dependency(self):
        d=fixture();z=d.iloc[:10].copy();z.state='NH';z.actual=999999
        for name in MODELS:
            m=TransferModel().fit(d,name);np.testing.assert_array_equal(m.predict(z),m.predict(z.drop(columns='actual')))
    def test_new_site_offset_zero(self):
        d=fixture();m=TransferModel().fit(d,'partial_pool_ridge');z=d.iloc[:8].copy();z.state='NH';a=m.predict(z);z.facility='12345';np.testing.assert_array_equal(a,m.predict(z))
    def test_type_conditional_distance(self):
        d=fixture();ood=TypeKNN().fit(d);q,flag=ood.score(d.iloc[:10]);self.assertTrue(np.isfinite(q).all());self.assertFalse(flag.any())
        z=d.iloc[:10].copy();z.load*=1e6;z.heat*=1e6;s,f=ood.score(z);self.assertTrue(f.all());self.assertTrue((s>q).all())
    def test_thresholds(self):
        a=np.arange(100.);q=thresholds(a);self.assertEqual(q['knn90'],90.)
        for k in ('knn50','knn70','knn90','knn95'):
            mask=select(np.array([0.,100.,np.inf]),np.array([False]*3),q,k);np.testing.assert_array_equal(mask,[True,False,False])
        np.testing.assert_array_equal(select(a[:2],[True,False],q,'marginal_support'),[False,True])
    def test_worst_site_interval(self):
        a=np.r_[np.ones(100),np.full(100,10.)];q,s=radii(a,np.zeros(200),['DE:1']*100+['DE:2']*100)
        self.assertGreaterEqual(q['worst_calibration_site'],q['pooled']);self.assertEqual(q['worst_calibration_site'],10.)
if __name__=='__main__':unittest.main()
