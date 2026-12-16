"""Exploratory post-result analyses, not additional independent validation."""
from study import *
def main():
    d=load_source(ROOT/'data/uci551_original.zip',ROOT/'data/source_manifest.json');X=features(d)
    tr=d.year<=2013;te=~tr;validate_split(d,tr,te);rows=[];assoc=[]
    sets={'full':list(FEATURES),'no_TEY':[f for f in FEATURES if f!='TEY_source'],'ambient_filter_only':list(FEATURES[:5])}
    for t in TARGETS:
        th=float(d.loc[tr,t].quantile(.9))
        for label,fs in sets.items():
            for name in ('ridge','hist_gradient_boosting'):
                p,nclip=fit_predict(name,X.loc[tr,fs],d.loc[tr,t],X.loc[te,fs])
                rows.append(dict(target=t,feature_set=label,model=name,negative_predictions_clipped=nclip,**score(d.loc[te,t],p,th)))
        for yr,g in d.groupby('year'):
            for f in ('TEY','TIT','TAT','AT','AH'):
                assoc.append(dict(target=t,year=yr,source_variable=f,spearman_rho=float(g[[t,f]].corr(method='spearman').iloc[0,1])))
    pd.DataFrame(rows).to_csv(ROOT/'results/feature_ablation_exploratory.csv',index=False)
    pd.DataFrame(assoc).to_csv(ROOT/'results/annual_associations.csv',index=False)
if __name__=='__main__':main()
