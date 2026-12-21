"""Audit all split keys, interval/decision rules and hierarchical calibration."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from study import ROOT
from rare_event import point_metrics,warning_metrics,risk_metrics,gates,read_protocol
def run(out=ROOT/'results/v0.7-rare-event'):
    out=Path(out);m=json.loads((out/'manifest.json').read_text());dtype={'facility':str,'unit':str}
    def read(f):return pd.read_csv(out/(f+'.csv'),dtype=dtype,float_precision='round_trip')
    p,w,r,c=[read(x) for x in ('points','warnings','risks','calibration_scores')]
    key=['scenario','state','facility','unit','date','hour']
    total=m['reused_rows']+sum(m['new_test_rows'].values())
    for z,slot,n in [(p,['model','interval'],6),(w,['policy'],3),(r,['classifier'],2)]:
        assert len(z)==total*n and not z.duplicated(key+slot).any() and z.groupby(key).size().eq(n).all()
        assert z.groupby(key).actual.nunique().eq(1).all()
        assert z.date.min()>='2024-07-01' and z.date.max()<'2025-01-01'
        assert set(z[z.scenario=='reused_prior_states'].state)<= {'ME','NH','CT','RI'}
        assert set(z[z.scenario=='untouched_new_states'].state)<= {'MA','VT'}
    assert len(p)==m['points_rows'] and len(w)==m['warnings_rows'] and len(r)==m['risks_rows']
    assert len(c)==m['calibration_rows']==2*(m['risk_cal_rows']+m['threshold_cal_rows'])
    for role,lo,hi in [('risk','2024-04-01','2024-05-01'),('threshold','2024-05-01','2024-07-01')]:
        z=c[c.role==role];assert set(z.state)<= {'ME','NH','CT','RI'} and z.date.min()>=lo and z.date.max()<hi
        assert not z.duplicated(key[1:]+['classifier']).any()
    assert c.p90.eq(m['p90']).all() and p.p90.eq(m['p90']).all() and w.p90.eq(m['p90']).all()
    assert set(r[r.scenario=='untouched_new_states'].facility).isdisjoint(set(c.facility))
    assert np.isfinite(p[['predicted','lower','upper']]).all().all() and (p.lower>=0).all() and (p.predicted>=p.lower).all() and (p.predicted<=p.upper).all() and (p.predicted<=p.point_cap+1e-12).all()
    assert p.groupby(key+['model']).predicted.nunique().eq(1).all()
    assert np.array_equal(r.feature_supported,np.isfinite(r.support_score)&(r.support_score<=r.support_threshold))
    assert r.score.between(0,1).all() and r.risk.between(0,1).all()
    # Verify warning decisions and score linkage without relying on the decision function.
    available=w.feature_supported&np.isfinite(w.low_cut)
    expected=np.where(~available,'abstain',np.where(w.score>=w.alert_cut,'alert',np.where(w.score<w.low_cut,'low_risk','abstain')))
    assert np.array_equal(expected,w.decision)
    assert (w.loc[available,'low_cut']<=w.loc[available,'alert_cut']).all()
    wlink=w.assign(classifier=np.where(w.policy=='row_pooled','row_logit','facility_tail_logit')).merge(r[key+['classifier','score','risk','actual','feature_supported']],on=key+['classifier'],suffixes=('_w','_r'),validate='many_to_one')
    assert len(wlink)==len(w)
    for k in ('score','risk','actual','feature_supported'):assert np.array_equal(wlink[k+'_w'],wlink[k+'_r'])
    plink=p.merge(r[r.classifier=='row_logit'][key+['actual','feature_supported']],on=key,suffixes=('_p','_r'),validate='many_to_one')
    assert len(plink)==len(p) and np.array_equal(plink.actual_p,plink.actual_r) and np.array_equal(plink.feature_supported_p,plink.feature_supported_r)
    # Verify empirical shrinkage and threshold records from the saved prior rows.
    bins=read('risk_bins');edges=read('score_edges');cuts=read('warning_cuts');radius=read('interval_radii')
    for clf in r.classifier.unique():
        x=c[(c.classifier==clf)&(c.role=='risk')].copy();e=edges[edges.classifier==clf].sort_values('index').edge.to_numpy();x['bin']=np.searchsorted(e,x.score,side='right');x['high']=x.actual>=m['p90']
        b=bins[bins.classifier==clf];gl=b[b.level=='global'].set_index('bin');ty=b[b.level=='type'].set_index(['unit_type','bin'])
        for row in b.itertuples():
            z=x[x.bin==row.bin]
            if row.level!='global':z=z[z.unit_type==row.unit_type]
            if row.level=='site_diagnostic_only':z=z[z.facility==row.group]
            assert len(z)==row.n and z.high.sum()==row.high
            prior=gl.loc[row.bin,'risk'] if row.level=='type' else (ty.loc[(row.unit_type,row.bin),'risk'] if row.level=='site_diagnostic_only' else None)
            v=(row.high+1)/(row.n+2) if prior is None else (row.high+200*prior)/(row.n+200)
            assert np.isclose(v,row.risk,rtol=0,atol=1e-12)
        q=r[r.classifier==clf];assert np.array_equal(q.bin,np.searchsorted(e,q.score,side='right'))
        joined=q.merge(b[b.level=='type'][['unit_type','bin','risk','n']],on=['unit_type','bin'],suffixes=('_test','_cal'),validate='many_to_one')
        assert len(joined)==len(q) and np.allclose(joined.risk_test,joined.risk_cal,rtol=0,atol=1e-12) and np.array_equal(joined.type_cal_bin_n,joined.n)
        t=c[(c.classifier==clf)&(c.role=='threshold')];cb=cuts[cuts.classifier==clf]
        for row in cb[cb.level!='hierarchical_low'].itertuples():
            z=t
            if row.level!='global':z=z[z.unit_type==row.unit_type]
            if row.level=='site':z=z[z.facility==row.site]
            h=z[z.actual>=m['p90']].score.sort_values().to_numpy()
            assert len(h)==row.high and len(z)==row.n
            if len(h)<30:assert pd.isna(row.cut)
            else:assert row.cut==h[int(np.floor(.05*len(h)))]
        for row in cb[cb.level=='hierarchical_low'].itertuples():
            tcut=cb[(cb.level=='type')&(cb.unit_type==row.unit_type)].cut.iloc[0]
            vals=cb[(cb.level=='global')|((cb.unit_type==row.unit_type)&cb.level.isin(['type','site']))].cut.dropna()
            assert (pd.isna(row.cut) if pd.isna(tcut) else row.cut==vals.min())
    for model in p.model.unique():
        # All interval rows share point values; verify saved radii against residuals independently.
        cal=read('residual_cal_'+model);err=cal.actual-cal.predicted;high=cal.actual>=m['p90']
        def q(x,alpha):
            a=np.sort(np.asarray(x,float));return a[int(np.ceil((len(a)+1)*(1-alpha)))-1]
        sym=q(abs(err),.10)
        s=p[(p.model==model)&(p.interval=='pooled_symmetric90')]
        assert np.allclose(s.lower,np.maximum(0,s.predicted-sym),rtol=0,atol=1e-12) and np.allclose(s.upper,s.predicted+sym,rtol=0,atol=1e-12)
        base_dn=max(0.,q(-err,.05));base_up=max(0.,q(err,.05),q(err[high],.05))
        for typ in cal.unit_type.unique():
            t=cal.unit_type==typ;dn=base_dn;up=base_up
            if t.sum()>=100:dn=max(dn,q(-err[t],.05),0.);up=max(up,q(err[t],.05),0.)
            if (t&high).sum()>=30:up=max(up,q(err[t&high],.05))
            for site in cal.loc[t,'facility'].unique():
                h=t&high&(cal.facility==site)
                if h.sum()>=30:up=max(up,q(err[h],.05))
            row=radius[(radius.model==model)&(radius.level=='hierarchical')&(radius.unit_type==typ)].iloc[0]
            assert np.isclose(row.down,dn) and np.isclose(row.up,up)
            s=p[(p.model==model)&(p.interval=='hierarchical_tail_guard')&(p.unit_type==typ)]
            assert np.allclose(s.lower,np.maximum(0,s.predicted-dn),rtol=0,atol=1e-12) and np.allclose(s.upper,s.predicted+up,rtol=0,atol=1e-12)
    pm=point_metrics(p);wm=warning_metrics(w);rm=risk_metrics(r);g=gates(wm,pm,read_protocol(ROOT)[0])
    for name,obj in [('point_metrics',pm),('warning_metrics',wm),('risk_metrics',rm),('gates',g)]:
        pd.testing.assert_frame_equal(obj,read(name),check_dtype=False,check_exact=False,rtol=1e-8,atol=1e-10)
    report=dict(status='pass',point_rows=len(p),warning_rows=len(w),risk_rows=len(r),calibration_rows=len(c),new_test_rows=sum(m['new_test_rows'].values()),gate_counts=g.groupby('scenario').status.value_counts().unstack(fill_value=0).to_dict(orient='index'))
    (out/'audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('out',nargs='?',default=ROOT/'results/v0.7-rare-event');run(a.parse_args().out)
