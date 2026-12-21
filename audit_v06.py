"""Audit evaluation universes, temporal separation and warning decisions."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from study import ROOT
from site_adaptation import summarize_points,summarize_warnings,research_gates,read_protocol
def run(out=ROOT/'results/v0.6-adaptation'):
    out=Path(out);m=json.loads((out/'manifest.json').read_text());cols={'facility':str,'unit':str}
    p=pd.read_csv(out/'points.csv',dtype=cols,float_precision='round_trip');w=pd.read_csv(out/'warnings.csv',dtype=cols,float_precision='round_trip');u=pd.read_csv(out/'support.csv',dtype=cols,float_precision='round_trip');f=pd.read_csv(out/'fits.csv',dtype=cols)
    key=['state','facility','unit','date','hour']
    assert len(p)==m['point_rows']==10*m['evaluation_rows'];assert len(w)==m['warning_rows']==11*m['evaluation_rows'];assert len(u)==m['support_rows']==3*m['evaluation_rows']
    for d,slot,n in [(p,['budget','model'],10),(w,['budget','policy'],11),(u,['budget'],3)]:
        assert not d.duplicated(key+slot).any() and d.groupby(key).size().eq(n).all()
        assert d.date.min()>='2024-07-01' and d.date.max()<'2025-01-01'
    assert f.loc[f.adapt_n>0,'adapt_last'].lt('2024-04-01').all()
    assert f.loc[f.cal_n>0,'cal_first'].ge('2024-04-01').all() and f.loc[f.cal_n>0,'cal_last'].lt('2024-07-01').all()
    assert (f.adapted==(f.adapt_n>=100)).all()
    assert (p.predicted>=0).all() and (p.predicted<=p.point_cap+1e-12).all()
    assert np.array_equal(p.loc[~p.adapted,'predicted'],p.loc[~p.adapted,'global_prediction'])
    local=w.budget>0;tail=w.policy.eq('site_tail_local_support');bad=local&((w.adapt_n<100)|(w.cal_n<100)|(tail&(w.cal_high_n<30)))
    assert not w.loc[bad,'supported'].any() and w.loc[bad,'lower'].isna().all()
    assert w.loc[w.supported,['lower','upper']].notna().all().all()
    assert w.loc[~w.supported,'decision'].eq('abstain').all() and w.loc[w.supported,'decision'].ne('abstain').all()
    assert (w.loc[w.supported&w.policy.ne('global_tail_guard'),'decision'].eq('alert')==(w.loc[w.supported&w.policy.ne('global_tail_guard'),'upper']>=m['p90'])).all()
    assert np.array_equal(u.local_supported,np.isfinite(u.support_score)&(u.support_score<=u.support_threshold))
    # independently tie warning and local-support records to point records
    z=w[local].merge(p[p.model=='offset'][key+['budget','predicted']],on=key+['budget'],suffixes=('_warning','_point'),validate='many_to_one')
    assert len(z)==local.sum() and np.array_equal(z.predicted_warning,z.predicted_point)
    z=w[local].merge(u[key+['budget','local_supported','global_supported']],on=key+['budget'],validate='many_to_one')
    available=z.lower.notna();sup=np.where(z.policy.eq('site_sym_global_support'),z.global_supported,z.local_supported)
    assert np.array_equal(z.supported,available&sup)
    pm=summarize_points(p,m['p90']);wm=summarize_warnings(w);g=research_gates(wm,read_protocol(ROOT)[0]['gates'])
    for name,obj in [('point_metrics',pm),('warning_metrics',wm),('gates',g)]:
        pd.testing.assert_frame_equal(obj,pd.read_csv(out/(name+'.csv')),check_dtype=False,check_exact=False,rtol=1e-8,atol=1e-10)
    r=dict(status='pass',evaluation_rows=m['evaluation_rows'],evaluation_facilities=m['evaluation_facilities'],point_rows=len(p),warning_rows=len(w),support_rows=len(u),gates=g.status.value_counts().to_dict());(out/'audit.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('out',nargs='?',default=ROOT/'results/v0.6-adaptation');run(a.parse_args().out)
