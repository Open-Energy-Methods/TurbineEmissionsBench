import unittest
import numpy as np
import pandas as pd
from external_benchmark import eligible,xfeatures,split,fitted_predictions,REQUIRED
class TestExternal(unittest.TestCase):
    def raw(self):
        base=dict(zip(REQUIRED,[None]*len(REQUIRED)))
        base.update({'State':'DE','Facility ID':'1','Facility Name':'test','Unit ID':'**3','Date':'2023-02-01','Hour':0,'Operating Time':1.,'Gross Load (MW)':100.,'Heat Input (mmBtu)':1000.,'Heat Input Measure Indicator':'Measured','NOx Rate (lbs/mmBtu)':.1,'NOx Rate Measure Indicator':'Measured','Primary Fuel Type':'Pipeline Natural Gas','Unit Type':'Combined cycle'})
        return pd.DataFrame([base])
    def test_filter(self):
        d=self.raw();parts=[d]
        for field,value in [('NOx Rate Measure Indicator','Substitute'),('Heat Input Measure Indicator','Measured and Substitute'),('Operating Time',.5),('Gross Load (MW)',0.),('Primary Fuel Type','Coal'),('Associated Stacks','CS1')]:
            q=d.copy();q[field]=value;q['Hour']=len(parts);parts.append(q)
        x,counts=eligible(pd.concat(parts,ignore_index=True),2023)
        self.assertEqual(len(x),1);self.assertEqual(x.unit.iloc[0],'**3');self.assertEqual(counts[0]['n'],7)
    def test_duplicate(self):
        d=self.raw()
        with self.assertRaises(ValueError):eligible(pd.concat([d,d]),2023)
    def test_year(self):
        with self.assertRaises(ValueError):eligible(self.raw(),2024)
    def test_feature_label_invariance(self):
        d,_=eligible(self.raw(),2023);x=xfeatures(d);d.actual=900
        pd.testing.assert_frame_equal(x,xfeatures(d))
    def test_split(self):
        frames=[]
        for date,y in [('2023-02-01',2023),('2023-11-01',2023),('2024-02-01',2024)]:
            for f in ('1','2'):
                frames.append(pd.DataFrame(dict(year=[y]*120,date=[pd.Timestamp(date)]*120,facility=[f]*120)))
        d=pd.concat(frames);tr,c,te=split(d,'unseen_facility','1')
        self.assertEqual(set(tr.facility),{'2'});self.assertEqual(set(c.facility),{'2'});self.assertEqual(set(te.facility),{'1'})
        assert tr.date.max()<c.date.min()<te.date.min()
    def test_positive_predictions(self):
        d=pd.DataFrame(dict(load=np.arange(1,201),heat=np.arange(1,201)*9,unit_type=['Combined cycle']*200,actual=np.linspace(0,.1,200)))
        for v in ('raw','positive_log'):
            c,t=fitted_predictions(d,xfeatures(d),xfeatures(d),'ridge',v)
            self.assertTrue(np.isfinite(t).all());self.assertTrue((t>=0).all())
if __name__=='__main__':unittest.main()
