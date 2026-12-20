"""Independent row/policy and gate integrity checks; study-gate failure is not an audit failure."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from study import ROOT
def audit(out):
    out=Path(out);m=json.loads((out/'manifest.json').read_text())
    p=pd.read_csv(out/'predictions.csv',dtype={'unit':str,'facility':str,'fold':str},float_precision='round_trip')
    c=pd.read_csv(out/'calibration_predictions.csv',dtype={'unit':str,'facility':str,'fold':str},float_precision='round_trip')
    f=pd.read_csv(out/'folds.csv',dtype={'fold':str});z=pd.read_csv(out/'metrics.csv');g=pd.read_csv(out/'gates.csv');t=pd.read_csv(out/'exact_tree_checks.csv',dtype={'fold':str})
    key=['scenario','fold','state','year','facility','unit','date','hour']
    assert len(p)==m['prediction_rows']==9*f.test_n.sum()
    assert len(c)==m['calibration_rows']==3*f.calibration_n.sum()
    assert not p.duplicated(key+['model','interval']).any() and not c.duplicated(key+['model']).any()
    assert p.groupby(key).size().eq(9).all() and c.groupby(key).size().eq(3).all()
    assert set(c.state)=={'DE'} and set(c.year)=={2023} and c.date.min()>='2023-10-01'
    assert set(p.year)=={2024}
    assert (p.lower>=0).all() and (p.predicted>=p.lower).all() and (p.predicted<=p.upper).all()
    assert np.isfinite(p[['actual','predicted','lower','upper','risk_score','risk_threshold']]).all().all()
    assert np.allclose(p.lower,np.maximum(0,p.predicted-p.down_radius),rtol=0,atol=1e-12)
    assert np.allclose(p.upper,p.predicted+p.up_radius,rtol=0,atol=1e-12)
    assert p.risk_score.between(0,1).all()
    supported=np.isfinite(p.ood_score)&(p.ood_score<=p.ood_threshold)
    assert (supported==p.supported).all()
    high=(p.actual>=p.train_p90)
    alert=(p.upper>=p.train_p90)|((p.interval=='tail_guard')&(p.risk_score>=p.risk_threshold))
    expected=np.where(supported,np.where(alert,'alert','low_risk'),'abstain')
    assert np.array_equal(expected,p.decision)
    # Check point invariance, identical risk decisions and support across methods; ordered guard radius.
    assert p.groupby(key+['model']).predicted.nunique().eq(1).all()
    assert p.groupby(key).supported.nunique().eq(1).all()
    assert p.groupby(key).risk_score.nunique().eq(1).all()
    radii=p.groupby(['scenario','fold','model','interval']).up_radius.first().unstack()
    assert (radii.tail_guard>=radii.asymmetric90).all()
    assert len(t)==len(f) and t.row_order_exact.all() and t.tree_exact.all()
    # Independently recompute tree ticks hash in exact source order per fold.
    import hashlib
    for row in t.itertuples():
        a=p[(p.scenario==row.scenario)&(p.fold==row.fold)&(p.model=='integer_tree')&(p.interval=='tail_guard')]
        ticks=np.rint(a.predicted.to_numpy()*1e6).astype('<i8')
        assert len(ticks)==row.n and hashlib.sha256(ticks.tobytes()).hexdigest()==row.ticks_sha256
    for row in z.itertuples():
        a=p[(p.scenario==row.scenario)&(p.model==row.model)&(p.interval==row.interval)]
        if row.group!='all':a=a[a[row.group]==row.value]
        h=a.actual>=a.train_p90;ac=a.decision!='abstain';low=a.decision=='low_risk';al=a.decision=='alert'
        assert len(a)==row.n and h.sum()==row.high_n and (h&low).sum()==row.false_reassurance_n and ac.sum()==row.n-row.abstain_n and (h&ac).sum()==row.supported_high_n and low.sum()==row.low_risk_n and al.sum()==row.alert_n
        assert np.isclose(np.sqrt(np.mean((a.actual-a.predicted)**2)),row.rmse)
    new=p[p.scenario=='new_ct_ri'];assert len(new)==9*m['new_state_rows']
    if not m['development_only']:
        assert set(new.state)<= {'CT','RI'} and len(new)>0
        assert new.facility.nunique()==m['new_state_facilities']
        assert new[(new.model=='mean')&(new.interval=='symmetric90')].groupby('state').size().to_dict()==m['state_counts']
    report=dict(status='pass',prediction_rows=len(p),calibration_rows=len(c),new_prediction_rows=len(new),exact_tree_folds=len(t),metric_rows=len(z),research_gate_counts=g.groupby(['scenario','status']).size().unstack(fill_value=0).to_dict(orient='index'))
    (out/'audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
    return report
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('output',nargs='?',default=ROOT/'results/v0.5-tail');audit(a.parse_args().output)
