import unittest
import numpy as np
import pandas as pd
from study import ROOT,load_source,features,TARGETS
from uncertainty import abs_quantile,interval_radii,regimes,regime_edges,split_history,predict_points,interval_scores
class TestUncertainty(unittest.TestCase):
    def test_order_statistic(self):
        self.assertEqual(abs_quantile(np.arange(1,11),.8),9)
        with self.assertRaises(ValueError):abs_quantile([1],.95)
    def test_fallback(self):
        r=np.r_[np.ones(100),np.full(50,5.)];c=np.r_[np.zeros(100,int),np.ones(50,int)]
        q,n,f=interval_radii(r,c,[0,1,2],.9,'regime')
        np.testing.assert_array_equal(q,[1.,5.,5.]);np.testing.assert_array_equal(n,[100,150,150]);np.testing.assert_array_equal(f,[False,True,True])
    def test_global(self):
        r=np.arange(100);q,n,f=interval_radii(r,np.zeros(100,int),[0,8],.9,'global')
        np.testing.assert_array_equal(q,[90,90]);np.testing.assert_array_equal(n,[100,100]);assert not f.any()
    def test_regime_edges(self):
        X=pd.DataFrame({'TEY_source':np.arange(9),'ambient_temperature_K':np.arange(9)})
        e=regime_edges(X);np.testing.assert_array_equal(regimes(X,e),[0,0,0,4,4,4,8,8,8])
    def test_interval_score(self):
        g=pd.DataFrame(dict(actual=[0.,2.,4.],predicted=[1.,2.,2.],lower=[0.,1.,1.],upper=[2.,3.,3.],train_p90=[3.5]*3,fallback=[False]*3))
        m=interval_scores(g,.8);self.assertAlmostEqual(m['coverage'],2/3);self.assertAlmostEqual(m['mean_interval_score'],(6+10)/3);self.assertEqual(m['false_reassurance_rate_among_tail'],1)
    def test_history_split_and_future_label_invariance(self):
        d=load_source(ROOT/'data/uci551_original.zip',ROOT/'data/source_manifest.json')
        b,cf,ci=split_history(d,2015);self.assertEqual(b.year.max(),2013);self.assertEqual(cf.source_row.max()+1,ci.source_row.min())
        test=d[d.year==2015].head(20).copy();Xc=features(ci.head(20));Xt=features(test)
        for v in ('raw','affine','log1p'):
            a,p=predict_points(b,cf,Xc,Xt,'NOX','ridge',v)
            perturbed=test.copy();perturbed['NOX']=999999;perturbed['CO']=999999
            q,s=predict_points(b,cf,Xc,features(perturbed),'NOX','ridge',v)
            np.testing.assert_array_equal(a,q);np.testing.assert_array_equal(p,s)
if __name__=='__main__':unittest.main()
