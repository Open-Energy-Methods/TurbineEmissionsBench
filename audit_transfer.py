"""Reproduce the v0.4 split, predictor, OOD distances, masks, radii and scores."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from study import ROOT,sha
from external_benchmark import load_external,metrics
from transfer import (read_protocol,load_states,fold_specs,site_ids,TypeKNN,TransferModel,MODELS,METHODS,POLICIES,QUANTILES,MIN_SITE,target_cap,summarize,summarize_fallback)

def audit(root=ROOT,output=None):
    root=Path(root);out=Path(output) if output else root/'results/v0.4-transfer';reg,rsha=read_protocol(root)
    m=json.loads((out/'run_manifest.json').read_text())
    if m['protocol_sha256']!=rsha or m['script_sha256']!=sha((root/'transfer.py').read_bytes()) or m['development_only']:raise ValueError('Wrong protocol or development-only artifact')
    de,dc=load_external(root);de['state']='DE';dc['state']='DE';new,nc,receipts=load_states(root)
    if json.loads((out/'source_receipt.json').read_text())!=receipts:raise ValueError('Source receipts')
    pd.testing.assert_frame_equal(pd.read_csv(out/'filter_counts.csv'),pd.concat([dc,nc],ignore_index=True),check_dtype=False)
    dtype={k:str for k in ('facility','unit','fold')};p=pd.read_csv(out/'predictions.csv',dtype=dtype,parse_dates=['date'],float_precision='round_trip');c=pd.read_csv(out/'calibration_predictions.csv',dtype=dtype,parse_dates=['date'],float_precision='round_trip')
    k=['scenario','fold','model'];keys=['state','year','facility','unit','date','hour']
    if p.duplicated(k+['interval']+keys).any() or c.duplicated(k+keys).any() or len(p)!=m['prediction_rows'] or len(c)!=m['calibration_rows']:raise ValueError('Duplicate, missing or unexpected keys')
    specs=list(fold_specs(de,new));expected={(sc,f,name) for sc,f,*_ in specs for name in MODELS}
    if set(map(tuple,p[k].drop_duplicates().to_numpy()))!=expected or set(map(tuple,c[k].drop_duplicates().to_numpy()))!=expected:raise ValueError('Incomplete folds')
    metadata=pd.read_csv(out/'folds.csv',dtype={'fold':str});se=pd.read_csv(out/'site_effects.csv',dtype={'fold':str});sr=pd.read_csv(out/'site_radii.csv',dtype={'fold':str})
    slots=0;bounded_n=0;max_pred=0.;n_bounded_above=0;new_pred=0
    for sc,f,tr,ca,te in specs:
        if set(tr.state)!={'DE'} or set(ca.state)!={'DE'} or set(tr.year)!={2023} or tr.date.max()>=ca.date.min() or ca.date.max()>=te.date.min():raise ValueError('Temporal or state leakage')
        if sc!='de_temporal' and (set(site_ids(tr))|set(site_ids(ca)))&set(site_ids(te)):raise ValueError('Facility leakage')
        if sc=='new_states' and set(te.state)!={'ME','NH'}:raise ValueError('Both fixed external states must contribute eligible rows')
        fr=metadata[(metadata.scenario==sc)&(metadata.fold==f)]
        if len(fr)!=1 or tuple(fr.iloc[0][['train_n','calibration_n','test_n']])!=(len(tr),len(ca),len(te)):raise ValueError('Fold metadata')
        cap=target_cap(tr);mean=float(tr.actual.mean());p90=float(tr.actual.quantile(.9))
        # Source join order, independent of evidence CSV order.
        def prep(z):
            z=z.copy();z['facility']=site_ids(z);return z.sort_values(keys).reset_index(drop=True)
        cat,tes=prep(ca),prep(te)
        # Recompute OOD in both sorted evaluation and calibration frames without changing input facility identity.
        def original_order(z):
            t=z.copy();t['facility']=site_ids(z);idx=t.sort_values(keys).index;return z.loc[idx]
        co=original_order(ca);to=original_order(te)
        ood=TypeKNN().fit(tr);cs,cm=ood.score(co);ts,tm=ood.score(to)
        qs=dict(zip(POLICIES[2:],np.quantile(cs,QUANTILES,method='higher')))
        for pol,q in qs.items():np.testing.assert_allclose(float(fr.iloc[0]['threshold_'+pol]),q,rtol=1e-12,atol=1e-12)
        for name in MODELS:
            mask=lambda z:(z.scenario==sc)&(z.fold==f)&(z.model==name)
            cc=c[mask(c)].sort_values(keys).reset_index(drop=True);gg=p[mask(p)]
            pd.testing.assert_frame_equal(cc[keys+['unit_type','actual']],cat[keys+['unit_type','actual']],check_dtype=False)
            np.testing.assert_allclose(cc.ood_score,cs,rtol=1e-12,atol=1e-12);np.testing.assert_array_equal(cc.outside_marginal,cm)
            # Refitting uses training labels only, exactly as frozen implementation.
            fit=TransferModel().fit(tr,name)
            pc=fit.predict(co.drop(columns='actual'));pt=fit.predict(to.drop(columns='actual'))
            np.testing.assert_allclose(cc.predicted,pc,rtol=1e-10,atol=1e-12)
            if name=='partial_pool_ridge':
                zz=se[(se.scenario==sc)&(se.fold==f)].sort_values('facility')
                np.testing.assert_array_equal(zz.facility,fit.model.sites);np.testing.assert_allclose(zz.logit_offset,fit.model.coef[-len(fit.model.sites):],rtol=1e-10,atol=1e-12)
            err=np.abs(cc.actual.to_numpy()-cc.predicted.to_numpy())
            def rq(e):return np.sort(e)[int(np.ceil((len(e)+1)*.9))-1]
            pooled=rq(err);site_q={s:rq(err[cc.facility==s]) for s in sorted(cc.facility.unique()) if (cc.facility==s).sum()>=MIN_SITE}
            ss=sr[mask(sr)].sort_values('facility');np.testing.assert_array_equal(ss.facility,list(site_q));np.testing.assert_allclose(ss.radius,list(site_q.values()),rtol=0,atol=1e-12)
            if set(gg.interval)!=set(METHODS):raise ValueError('Missing interval method')
            for method in METHODS:
                g=gg[gg.interval==method].sort_values(keys).reset_index(drop=True);slots+=1
                pd.testing.assert_frame_equal(g[keys+['unit_type','actual']],tes[keys+['unit_type','actual']],check_dtype=False)
                np.testing.assert_allclose(g.predicted,pt,rtol=1e-10,atol=1e-12)
                np.testing.assert_allclose(g.ood_score,ts,rtol=1e-12,atol=1e-12);np.testing.assert_array_equal(g.outside_marginal,tm)
                for col,val in [('point_cap',cap),('train_mean',mean),('train_p90',p90)]:np.testing.assert_allclose(g[col],val,rtol=0,atol=1e-12)
                q=pooled if method=='pooled' else max([pooled,*site_q.values()])
                np.testing.assert_allclose(g.radius,q,rtol=0,atol=1e-12)
                np.testing.assert_allclose(g.lower,np.maximum(0,g.predicted-q),rtol=1e-12,atol=1e-12);np.testing.assert_allclose(g.upper,g.predicted+q,rtol=1e-12,atol=1e-12)
                for pol in POLICIES:
                    a=np.ones(len(g),bool) if pol=='all' else ~tm&np.isfinite(ts) if pol=='marginal_support' else np.isfinite(ts)&(ts<=qs[pol])
                    np.testing.assert_array_equal(g[pol],a)
                if name.startswith('bounded') or name=='partial_pool_ridge':
                    bounded_n+=len(g);max_pred=max(max_pred,float(g.predicted.max()))
                    n_bounded_above+=int((g.predicted>cap+1e-12).sum())
                    if (g.predicted<0).any():raise ValueError('Negative bounded prediction')
                if sc=='new_states':new_pred+=len(g)
    if n_bounded_above:raise ValueError('Point cap exceeded')
    summary=summarize(p);pd.testing.assert_frame_equal(pd.read_csv(out/'metrics.csv'),summary,check_dtype=False,rtol=1e-10,atol=1e-10)
    fb=summarize_fallback(p);pd.testing.assert_frame_equal(pd.read_csv(out/'fallback_metrics.csv'),fb,check_dtype=False,rtol=1e-10,atol=1e-10)
    macro=summary[summary.group=='facility'].groupby(['scenario','model','interval','policy'],sort=True).agg(sites=('group_value','size'),sites_with_predictions=('rmse','count'),mean_site_retained=('retained','mean'),mean_site_rmse=('rmse','mean'),mean_site_coverage=('coverage','mean'),worst_site_coverage=('coverage','min')).reset_index()
    pd.testing.assert_frame_equal(pd.read_csv(out/'site_macro_metrics.csv'),macro,check_dtype=False,rtol=1e-10,atol=1e-10)
    audit=dict(status='pass',source_de_eligible_rows=len(de),source_new_eligible_rows=len(new),new_state_rows={k:int(v) for k,v in new.groupby('state').size().items()},new_state_facilities=int(site_ids(new).nunique()),new_state_units=int(new[['state','facility','unit']].drop_duplicates().shape[0]),prediction_rows=len(p),calibration_rows=len(c),new_state_prediction_rows=new_pred,folds=len(specs),model_interval_slots=slots,metric_rows=len(summary),bounded_prediction_rows=bounded_n,bound_violations=n_bounded_above,max_bounded_prediction=max_pred,source_checksums_verified=True,training_calibration_state_and_site_disjointness_verified=True,predictions_refit_verified=True,ood_scores_and_policy_masks_recomputed=True,intervals_and_metrics_recomputed=True,new_state_labels_used_for_training_or_calibration=False)
    (out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n');print(json.dumps(audit,indent=2));return audit
if __name__=='__main__':audit()
