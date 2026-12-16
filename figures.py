from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'figures';OUT.mkdir(exist_ok=True)
M=pd.read_csv(ROOT/'results/metrics.csv');A=pd.read_csv(ROOT/'results/annual_summary.csv');P=pd.read_csv(ROOT/'results/holdout_predictions.csv');B=pd.read_csv(ROOT/'results/paired_block_sensitivity.csv')
labels={'mean':'Training mean','ridge':'Ridge','hist_gradient_boosting':'Histogram boosting'}
for t in ['CO','NOX']:
    g=M[(M.target==t)&(M.year.astype(str)=='pooled')];fig,ax=plt.subplots(figsize=(7.4,4.2));x=np.arange(3)
    for j,(n,label) in enumerate(labels.items()):
        v=[g[(g.model==n)&(g.split==s)].rmse.iloc[0] for s in ['dev_2012','dev_2013','final']]
        ax.bar(x+(j-1)*.25,v,.24,label=label)
    ax.set_xticks(x,['2012','2013','2014–15']);ax.set_ylabel('RMSE (source mg/m³)');ax.set_title(t+': forward-year errors');ax.legend();fig.tight_layout();fig.savefig(OUT/f'{t.lower()}_forward_rmse.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.4,4.2));q=P[P.target==t];means=q.groupby('year')[['actual',*labels]].mean()
    ax.plot(A.year,A[f'{t}_mean'],'o-',label='Measured annual mean')
    for n in labels:ax.plot(means.index,means[n],'o--',label=labels[n])
    ax.axvline(2013.5,ls=':');ax.set_xticks(A.year);ax.set_ylabel('Source mg/m³');ax.legend();fig.tight_layout();fig.savefig(OUT/f'{t.lower()}_annual_shift.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots();g=B[B.target==t];ax.errorbar(g.delta_rmse_median,g.block_rows,xerr=[g.delta_rmse_median-g.delta_rmse_p025,g.delta_rmse_p975-g.delta_rmse_median],fmt='o',capsize=4);ax.axvline(0,ls=':');ax.set_yticks([32,64,128]);ax.set_ylabel('Published rows per block');ax.set_xlabel('Boosting − ridge RMSE');fig.tight_layout();fig.savefig(OUT/f'{t.lower()}_block_sensitivity.png',dpi=160);plt.close(fig)
