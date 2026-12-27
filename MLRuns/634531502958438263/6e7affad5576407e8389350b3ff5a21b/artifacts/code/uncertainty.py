"""Paired, class-stratified test bootstrap for fixed CV finalists."""
import numpy as np
from sklearn.metrics import roc_auc_score

def compare(y_unpaid,first,second,seed=42,draws=2000):
    positive=np.flatnonzero(y_unpaid==1)
    negative=np.flatnonzero(y_unpaid==0)
    # Group tied probabilities so a tie contributes half a pair.
    groups=[np.unique(scores,return_inverse=True)[1] for scores in [first,second]]
    def auc(g,pos,neg):
        n=g.max()+1
        positives=np.bincount(g[pos],minlength=n)
        negatives=np.bincount(g[neg],minlength=n)
        return (positives @ (negatives.cumsum()-.5*negatives))/(len(pos)*len(neg))
    exact=np.array([auc(g,positive,negative) for g in groups])
    assert np.allclose(exact,[roc_auc_score(y_unpaid,s) for s in [first,second]])
    rng=np.random.default_rng(seed)
    scores=np.empty((draws,2))
    for j in range(draws):
        pos=rng.choice(positive,len(positive),replace=True)
        neg=rng.choice(negative,len(negative),replace=True)
        scores[j]=[auc(g,pos,neg) for g in groups]
    lower,upper=np.quantile(scores[:,0],[.025,.975])
    lo,hi=np.quantile(scores[:,0]-scores[:,1],[.025,.975])
    return dict(test_auc_lower95=float(lower),test_auc_upper95=float(upper),
                test_auc_difference=float(exact[0]-exact[1]),difference_lower95=float(lo),
                difference_upper95=float(hi),bootstrap_samples=draws)
