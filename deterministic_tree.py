"""Small deterministic integer histogram boosting alternative to float HGB.
All split comparisons use exact Python integer arithmetic. Quantization is
explicit and leaf updates use half-away-from-zero integer division. This is
a new estimator, not a numerically modified replay of sklearn HGB.
"""
from dataclasses import dataclass
import numpy as np

SCALE=1000
Y_SCALE=1_000_000
ROUNDS=40
DEPTH=2
MIN_LEAF=40
N_CUT=15
RATE_DEN=5

def round_div(num,den):
    if den<=0:raise ValueError("Nonpositive denominator")
    return (1 if num>=0 else -1)*((2*abs(int(num))+int(den))//(2*int(den)))

def integer_features(d):
    x=d[['load','heat']].to_numpy(dtype=float)
    if not np.isfinite(x).all() or (x<=0).any() or (x>1e9).any():raise ValueError("Invalid input domain")
    x=np.rint(x*SCALE).astype(np.int64)
    load,heat=x.T
    if not d.unit_type.isin(['Combustion turbine','Combined cycle']).all():raise ValueError('Unknown unit type')
    # For very small positive load, one integer tick prevents zero division.
    rate=np.array([round_div(int(h)*SCALE,max(int(l),1)) for h,l in zip(heat,load)],dtype=np.int64)
    return np.column_stack([load,heat,rate,(d.unit_type=='Combined cycle').to_numpy(dtype=np.int64)])

@dataclass(frozen=True)
class Node:
    value:int=0
    feature:int=-1
    threshold:int=0
    left:object=None
    right:object=None
    def predict(self,X):
        if self.feature<0:return np.full(len(X),self.value,dtype=np.int64)
        m=X[:,self.feature]<=self.threshold
        out=np.empty(len(X),np.int64)
        out[m]=self.left.predict(X[m]);out[~m]=self.right.predict(X[~m]);return out

class IntegerTree:
    def fit(self,d):
        X=integer_features(d)
        real=d.actual.to_numpy(float)
        if not len(real) or not np.isfinite(real).all() or (real<0).any() or real.max()>100:raise ValueError('Invalid target')
        y=np.rint(real*Y_SCALE).astype(np.int64)
        if len(y)<2*MIN_LEAF or len(y)>10_000_000:raise ValueError('Training size outside validated integer domain')
        self.cap=round_div(5*int(y.max()),4)
        self.base=round_div(int(y.sum()),len(y))
        pred=np.full(len(y),self.base,dtype=np.int64)
        self.cuts=[]
        for j in range(X.shape[1]):
            s=np.sort(X[:,j]);self.cuts.append(tuple(sorted(set(int(s[(len(s)-1)*k//(N_CUT+1)]) for k in range(1,N_CUT+1)))))
        self.trees=[]
        for _ in range(ROUNDS):
            residual=y-pred
            node=self._build(X,residual,DEPTH)
            self.trees.append(node);pred=np.clip(pred+node.predict(X),0,self.cap)
        return self
    def _build(self,X,r,depth):
        n=len(r);total=int(r.sum())
        leaf=Node(round_div(total,n*RATE_DEN))
        if depth==0 or n<2*MIN_LEAF:return leaf
        best=None;best_num=total*total;best_den=n
        for j,cuts in enumerate(self.cuts):
            order=np.argsort(X[:,j],kind='stable')
            xx=X[order,j];sums=np.cumsum(r[order],dtype=np.int64)
            for c in cuts:
                l=int(np.searchsorted(xx,c,side='right'));rr=n-l
                if min(l,rr)<MIN_LEAF:continue
                a=int(sums[l-1]);b=total-a
                num=a*a*rr+b*b*l;den=l*rr
                # Fixed iteration/tie order, no floating point impurity.
                if num*best_den>best_num*den:
                    best_num,best_den=num,den;best=(j,c)
        if best is None:return leaf
        j,c=best;m=X[:,j]<=c
        return Node(feature=j,threshold=c,left=self._build(X[m],r[m],depth-1),right=self._build(X[~m],r[~m],depth-1))
    def predict_ticks(self,d):
        X=integer_features(d);p=np.full(len(X),self.base,dtype=np.int64)
        for t in self.trees:p=np.clip(p+t.predict(X),0,self.cap)
        return p
    def predict(self,d):return self.predict_ticks(d)/Y_SCALE
