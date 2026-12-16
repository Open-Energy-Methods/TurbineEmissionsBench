"""One-turbine empirical CO and NOx monitoring; not a combustor calibration."""
from pathlib import Path
import hashlib,io,json,zipfile,platform
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score
ROOT=Path(__file__).resolve().parent
YEARS={2011:7411,2012:7628,2013:7152,2014:7158,2015:7384}
SOURCE_COLUMNS=['AT','AP','AH','AFDP','GTEP','TIT','TAT','TEY','CDP','CO','NOX']
TARGETS=('CO','NOX')
FEATURES=('ambient_temperature_K','ambient_pressure_ratio','relative_humidity_pct','inlet_filter_loss_fraction','throughput_proxy','turbine_inlet_K','turbine_temperature_drop_fraction','TEY_source')
MODELS=('mean','ridge','hist_gradient_boosting')
SEED=551
def sha(b):return hashlib.sha256(b).hexdigest()
def load_source(path,manifest_path):
    m=json.loads(Path(manifest_path).read_text());raw=Path(path).read_bytes()
    if sha(raw)!=m['original_zip_sha256']:raise ValueError('Original archive SHA-256 mismatch')
    frames=[]
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        if set(z.namelist())!={f'gt_{y}.csv' for y in YEARS}:raise ValueError('Unexpected archive members')
        for year,n in YEARS.items():
            b=z.read(f'gt_{year}.csv')
            if sha(b)!=m['years'][str(year)]['original_csv_sha256']:raise ValueError(f'CSV hash mismatch {year}')
            d=pd.read_csv(io.BytesIO(b))
            if list(d.columns)!=SOURCE_COLUMNS or len(d)!=n or not np.isfinite(d.to_numpy(dtype=float)).all():raise ValueError(f'Invalid source {year}')
            if (d[list(TARGETS)]<0).any().any():raise ValueError('Negative concentration')
            d.insert(0,'source_row',np.arange(1,n+1));d.insert(0,'year',year);frames.append(d)
    return pd.concat(frames,ignore_index=True)
def features(d):
    ta=d.AT+273.15;pa=d.AP*100.;drop=d.AFDP*100.;tit=d.TIT+273.15;tat=d.TAT+273.15
    if ((ta<=0)|(pa<=0)|(drop<0)|(drop>=pa)|(tit<=0)|(tat<=0)).any():raise ValueError('Invalid input')
    return pd.DataFrame(dict(ambient_temperature_K=ta,ambient_pressure_ratio=pa/101325.,relative_humidity_pct=d.AH,inlet_filter_loss_fraction=drop/pa,throughput_proxy=(pa-drop)/101325.*np.sqrt(288.15/ta),turbine_inlet_K=tit,turbine_temperature_drop_fraction=(tit-tat)/tit,TEY_source=d.TEY),index=d.index).loc[:,FEATURES]
def model(name):
    if name=='mean':return DummyRegressor(strategy='mean')
    if name=='ridge':return make_pipeline(StandardScaler(),Ridge(alpha=10.0))
    if name=='hist_gradient_boosting':return HistGradientBoostingRegressor(max_iter=180,max_leaf_nodes=15,min_samples_leaf=40,learning_rate=.07,l2_regularization=2.,early_stopping=False,random_state=SEED)
    raise ValueError(name)
def score(y,p,threshold):
    y=np.asarray(y);p=np.asarray(p);e=p-y;actual=y>=threshold;predicted=p>=threshold
    tp=int((actual&predicted).sum());fp=int((~actual&predicted).sum());fn=int((actual&~predicted).sum());tn=int((~actual&~predicted).sum())
    return dict(n=len(y),rmse=float(np.sqrt(np.mean(e**2))),mae=float(np.mean(abs(e))),bias=float(np.mean(e)),tail_n=int(actual.sum()),tail_mae=float(np.mean(abs(e[actual]))) if actual.any() else None,tail_recall=tp/(tp+fn) if tp+fn else None,tail_precision=tp/(tp+fp) if tp+fp else None,tail_average_precision=float(average_precision_score(actual,p)) if actual.any() and (~actual).any() else None,tp=tp,fp=fp,fn=fn,tn=tn)
def fit_predict(name,Xtr,ytr,Xte):
    m=model(name);m.fit(Xtr,ytr);raw=m.predict(Xte);return np.maximum(raw,0),int((raw<0).sum())
def support(train,test):return test.lt(train.min())|test.gt(train.max())
def split(d,years):return d.year.isin(years)
def validate_split(d,train,test):
    if not train.any() or not test.any() or (train&test).any() or d.loc[train,'year'].max()>=d.loc[test,'year'].min():raise ValueError('Temporal split violation')
def block_indices(n,b,rng):
    if b<1 or b>n:raise ValueError('Invalid block size')
    starts=rng.integers(0,n-b+1,size=int(np.ceil(n/b)))
    return (starts[:,None]+np.arange(b)).ravel()[:n]
def paired_block(d,block,draws=400):
    rng=np.random.default_rng(SEED+block);groups=[g for _,g in d.groupby('year',sort=True)];out=[]
    for _ in range(draws):
        z=pd.concat([g.iloc[block_indices(len(g),block,rng)] for g in groups])
        ea=(z.ridge-z.actual).to_numpy();eb=(z.hist_gradient_boosting-z.actual).to_numpy()
        out.append(np.sqrt(np.mean(eb**2))-np.sqrt(np.mean(ea**2)))
    return dict(block_rows=block,draws=draws,delta_rmse_p025=float(np.quantile(out,.025)),delta_rmse_median=float(np.median(out)),delta_rmse_p975=float(np.quantile(out,.975)))
def run(root=ROOT):
    root=Path(root);out=root/'results';out.mkdir(exist_ok=True,parents=True)
    d=load_source(root/'data/uci551_original.zip',root/'data/source_manifest.json');X=features(d)
    records=[];preds=[];tail=[];coeff=[];support_rows=[];bootstrap=[];strat=[]
    for t in TARGETS:
        for train_years,test_years,label in [([2011],[2012],'dev_2012'),([2011,2012],[2013],'dev_2013'),([2011,2012,2013],[2014,2015],'final')]:
            tr=split(d,train_years);te=split(d,test_years);validate_split(d,tr,te)
            Xtr,Xte=X.loc[tr],X.loc[te];ytr,yte=d.loc[tr,t],d.loc[te,t];th=float(ytr.quantile(.9))
            flag=support(Xtr,Xte);pframe=d.loc[te,['year','source_row']].copy();pframe['target']=t;pframe['actual']=yte;pframe['train_p90']=th;pframe['outside_train_marginal_range']=flag.any(axis=1)
            for name in MODELS:
                p,nclip=fit_predict(name,Xtr,ytr,Xte);pframe[name]=p
                for yr in ['pooled',*test_years]:
                    mask=np.ones(len(p),dtype=bool) if yr=='pooled' else pframe.year.to_numpy()==yr
                    records.append(dict(target=t,split=label,year=yr,model=name,train_n=int(tr.sum()),train_p90=th,negative_predictions_clipped=nclip if yr=='pooled' else None,**score(yte.to_numpy()[mask],p[mask],th)))
            if label!='final':continue
            preds.append(pframe)
            for yr in test_years:
                q=flag.loc[pframe.year==yr]
                for f in FEATURES:support_rows.append(dict(year=yr,feature=f,n=len(q),outside_n=int(q[f].sum()),outside_fraction=float(q[f].mean())))
                support_rows.append(dict(year=yr,feature='any',n=len(q),outside_n=int(q.any(axis=1).sum()),outside_fraction=float(q.any(axis=1).mean())))
            for key,grp in pframe.groupby('outside_train_marginal_range'):
                for name in MODELS:tail.append(dict(target=t,outside_train_range=bool(key),model=name,**score(grp.actual,grp[name],th)))
            for b in (32,64,128):bootstrap.append(dict(target=t,**paired_block(pframe,b)))
            m=model('ridge').fit(Xtr,ytr)
            for f,c in zip(FEATURES,m[-1].coef_):coeff.append(dict(target=t,feature=f,standardized_coefficient=float(c)))
            edges=np.r_[-np.inf,np.unique(d.loc[tr,'TEY'].quantile([.25,.5,.75]).to_numpy()),np.inf]
            for yr in YEARS:
                sub=d[d.year==yr].copy();sub['band']=pd.cut(sub.TEY,edges,include_lowest=True,labels=False)
                for b,g in sub.groupby('band'):
                    strat.append(dict(target=t,year=yr,TEY_band=int(b)+1,band_lower=None if not np.isfinite(edges[b]) else float(edges[b]),band_upper=None if not np.isfinite(edges[b+1]) else float(edges[b+1]),n=len(g),mean=float(g[t].mean()),median=float(g[t].median()),p90=float(g[t].quantile(.9))))
    metrics=pd.DataFrame(records);metrics.to_csv(out/'metrics.csv',index=False)
    pd.concat(preds).to_csv(out/'holdout_predictions.csv',index=False)
    pd.DataFrame(tail).to_csv(out/'support_metrics.csv',index=False)
    pd.DataFrame(support_rows).drop_duplicates().to_csv(out/'feature_support.csv',index=False)
    pd.DataFrame(bootstrap).to_csv(out/'paired_block_sensitivity.csv',index=False)
    pd.DataFrame(coeff).to_csv(out/'ridge_coefficients.csv',index=False)
    pd.DataFrame(strat).to_csv(out/'tey_stratification.csv',index=False)
    annual=d.groupby('year')[list(TARGETS)].agg(['count','mean','median','std','min','max']);annual.columns=['_'.join(c) for c in annual.columns];annual.to_csv(out/'annual_summary.csv')
    manifest=dict(source_archive_sha256=sha((root/'data/uci551_original.zip').read_bytes()),rows_by_year=YEARS,development_years=[2011,2012,2013],evaluation_years=[2014,2015],seed=SEED,features=list(FEATURES),targets=list(TARGETS),models={n:str(model(n)) for n in MODELS},target_units='source-reported mg/m3; reference conditions unspecified',python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,study_sha256=sha(Path(__file__).read_bytes()))
    (out/'run_manifest.json').write_text(json.dumps(manifest,indent=2))
    print(metrics.query("split=='final' and year=='pooled'")[['target','model','rmse','mae','bias']].to_string(index=False))
    return metrics
if __name__=='__main__':run()
