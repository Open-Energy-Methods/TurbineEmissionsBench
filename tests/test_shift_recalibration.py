import unittest
import numpy as np
import pandas as pd
from shift_recalibration import distributions,calibration,apply_calibration,get_history,predict_year,rows_block_delta,registry
from study import ROOT,FEATURES,load_source,features
class TestShift(unittest.TestCase):
    def test_identity(self):
        r,_=registry(ROOT);self.assertEqual(r["retrospective_evaluation_years"],[2014,2015]);self.assertTrue(r["evaluation_previously_seen"])
    def test_drift(self):
        a=np.arange(100.);s=distributions(a,a)
        self.assertAlmostEqual(s["js_divergence"],0);self.assertAlmostEqual(s["ks_statistic"],0)
        s=distributions(a,a+200.);self.assertAlmostEqual(s["ks_statistic"],1);self.assertAlmostEqual(s["outside_reference_fraction"],1)
        self.assertGreater(s["js_divergence"],.7)
    def test_constant(self):
        self.assertAlmostEqual(distributions([1,1],[1,1])["js_divergence"],0)
        self.assertAlmostEqual(distributions([1,1],[2,2])["js_divergence"],1)
    def test_calibration_bounds(self):
        q=calibration([0,2,4,6], [100,120,140], [0,1,2])
        self.assertTrue(q["offset_capped"]);self.assertTrue(q["slope_capped"]);self.assertEqual(q["slope"],1.5)
        self.assertEqual(q["offset"],3.)
        p,n=apply_calibration([0,100],dict(center=0,offset=-3,slope=1),"bias")
        np.testing.assert_array_equal(p,[0,97]);self.assertEqual(n,1)
    def test_bias_exact(self):
        q=calibration([0,10,20],[2,3,4],[1,2,3])
        self.assertEqual(q["offset"],1);self.assertEqual(q["slope"],1.)
        np.testing.assert_allclose(apply_calibration([3,5],q,"affine")[0],[4,6])
    def test_history(self):
        h=pd.DataFrame(dict(year=[2011,2012],source_row=[1,1]))
        lag,cal=get_history(h,2013);self.assertEqual(lag.tolist(),[True,False]);self.assertEqual(cal.tolist(),[False,True])
        with self.assertRaises(ValueError):get_history(h,2012)
        with self.assertRaises(ValueError):get_history(h[h.year!=2012],2013)
    def test_future_labels_do_not_change_predictions(self):
        d=load_source(ROOT/"data/uci551_original.zip",ROOT/"data/source_manifest.json")
        h=d[d.year<2013].groupby("year").head(100);z=d[d.year==2013].head(100).copy()
        a,c=predict_year(h,features(z),2013,"CO","ridge")
        z["CO"]=1e9;z["NOX"]=1e9
        b,k=predict_year(h,features(z),2013,"CO","ridge")
        self.assertEqual(c,k)
        for name in a:np.testing.assert_array_equal(a[name][0],b[name][0])
        self.assertEqual(set(a),{"lagged","lagged_bias","lagged_gated_bias","lagged_affine","expanding","last_year_only"})
    def test_paired(self):
        a=pd.DataFrame(dict(year=[2014]*100,source_row=np.arange(100),actual=np.ones(100),predicted=np.ones(100)*2));b=a.copy();b["predicted"]=3
        r=rows_block_delta(a,b,16,20);self.assertEqual(r["delta_rmse_median"],-1)
        with self.assertRaises(ValueError):rows_block_delta(a,b.iloc[:-1],16,20)
if __name__=="__main__":unittest.main()
