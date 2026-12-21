"""Audit the immutable reference keys, alert transitions and reported counts."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from high_event_coverage import KEY,POLICIES,P90,protocol,verify_reference,qualification,diagnostics
from rare_event import read_protocol
from study import ROOT
def audit(root=ROOT,ref=None,out=None):
    root=Path(root);ref=Path(ref or root/'hosted-v07');out=Path(out or root/'results/v0.8-coverage')
    verify_reference(root,ref)
    kwargs=dict(dtype={'unit':str,'facility':str},float_precision='round_trip')
    d=pd.read_csv(out/'decisions.csv',**kwargs)
    w=pd.read_csv(ref/'warnings.csv',**kwargs);w=w[w.policy=='tail_hierarchical'].rename(columns={'decision':'v07_reference'})
    cols=KEY+['scenario','unit_type','actual','p90','score','alert_cut','low_cut','feature_supported','support_score','support_threshold','v07_reference']
    assert not d.duplicated(KEY+['scenario']).any()
    pd.testing.assert_frame_equal(d[cols].reset_index(drop=True),w[cols].reset_index(drop=True),check_dtype=False,check_exact=True)
    assert (d.p90==P90).all()
    cuts=pd.read_csv(out/'high_support_cuts.csv')
    for row in cuts.itertuples():
        assert row.qualified==(row.fit_high_n>=20 and row.cal_high_n>=30)
        z=d[d.unit_type==row.unit_type]
        if row.qualified:
            assert 0<=row.cut90<=row.cut95
            np.testing.assert_allclose(z.high_cut90,row.cut90,rtol=1e-12)
            np.testing.assert_allclose(z.high_cut95,row.cut95,rtol=1e-12)
        else:
            assert z.high_cut90.isna().all() and z.high_cut95.isna().all()
    qual=d.low_cut.notna()&d.high_cut90.notna()
    np.testing.assert_array_equal(d.type_qualified,qual)
    for quant in (90,95):
        np.testing.assert_array_equal(d['high_supported'+str(quant)],qual&np.isfinite(d.high_dist)&(d.high_dist<=d['high_cut'+str(quant)]))
    for pol,quant in [('high_support90',90),('high_support95',95),('score_only_diagnostic',None)]:
        rescue=(d.v07_reference=='abstain')&qual&(d.score>=d.alert_cut)
        if quant:rescue&=np.isfinite(d.high_dist)&(d.high_dist<=d['high_cut'+str(quant)])
        np.testing.assert_array_equal(d[pol],np.where(rescue,'alert',d.v07_reference))
        np.testing.assert_array_equal(d[pol]=='low_risk',d.v07_reference=='low_risk')
    for a,b in zip(POLICIES,POLICIES[1:]):assert not ((d[a]=='alert')&(d[b]!='alert')).any()
    m=pd.read_csv(out/'metrics.csv',dtype={'value':str})
    for r in m.itertuples():
        z=d[d.scenario==r.scenario]
        if r.group!='all':z=z[z[r.group]==r.value]
        h=z.actual>=P90;al=z[r.policy]=='alert';lo=z[r.policy]=='low_risk';ab=z[r.policy]=='abstain'
        rescue=(z.v07_reference=='abstain')&al
        for key,n in dict(n=len(z),high_n=h.sum(),alert_n=al.sum(),low_risk_n=lo.sum(),abstain_n=ab.sum(),high_alert_n=(h&al).sum(),high_low_n=(h&lo).sum(),high_abstain_n=(h&ab).sum(),false_alert_n=(~h&al).sum(),rescued_n=rescue.sum(),rescued_high_n=(rescue&h).sum(),rescued_false_n=(rescue&~h).sum(),supported_high_n=(h&~ab).sum()).items():
            assert getattr(r,key)==n,(r.scenario,r.policy,r.value,key)
        def div(a,b):return a/b if b else np.nan
        for key,val in dict(nonabstain_fraction=div((~ab).sum(),len(z)),low_risk_fraction=div(lo.sum(),len(z)),false_reassurance_rate_all_high=div((h&lo).sum(),h.sum()),supported_high_alert_recall=div((al&h).sum(),(h&~ab).sum()),high_retention=div((h&~ab).sum(),h.sum()),all_high_alert_recall=div((h&al).sum(),h.sum()),alert_precision=div((h&al).sum(),al.sum()),false_alerts_per_1000_nonhigh=1000*div((~h&al).sum(),(~h).sum())).items():
            np.testing.assert_allclose(getattr(r,key),val,rtol=1e-10,atol=1e-12)
    # Verify all reports and freeze the original point coverage.
    reg,_=protocol(root);old,_=read_protocol(root)
    g=qualification(m,pd.read_csv(ref/'gates.csv'),reg,old)
    di,reason=diagnostics(d)
    for n,z in [('gates',g),('diagnostics',di),('reasons',reason)]:
        pd.testing.assert_frame_equal(z,pd.read_csv(out/(n+'.csv')),check_dtype=False,rtol=1e-10,atol=1e-12)
    result={'status':'pass','rows':len(d),'metric_rows':len(m),'gate_rows':len(g),'reference_exact':True,'alert_only_transition':True,'primary_gate_counts':{sc:{str(k):int(v) for k,v in x.status.value_counts().items()} for sc,x in g[g.policy=='high_support90'].groupby('scenario')}}
    (out/'audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2));return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reference');p.add_argument('--output');a=p.parse_args();audit(ref=a.reference,out=a.output)
