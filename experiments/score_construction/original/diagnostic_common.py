"""Historical pure score/statistic helpers; no author paths, data loaders or task guards."""
import numpy as np
from sklearn.metrics import roc_auc_score

def auc(y,s,mask=None):
    if mask is not None:y=y[mask];s=s[mask]
    if len(y)==0 or len(np.unique(y))<2:return None
    mx=np.max(s[np.isfinite(s)]) if np.any(np.isfinite(s)) else 1.
    s=np.nan_to_num(s,nan=0.,posinf=mx*2,neginf=0.)
    return float(roc_auc_score(y,s))

def counts(mask,y):
    mask=np.asarray(mask,dtype=bool)
    return {'total':int(mask.sum()),'positive':int((mask&(y==1)).sum()),'negative':int((mask&(y==0)).sum())}

def default_summary(y,s,masks):
    d={'n_frames':len(y),'positive':int((y==1).sum()),'negative':int((y==0).sum()),
       'nonfinite':counts(~np.isfinite(s),y),'nan':counts(np.isnan(s),y),'posinf':counts(np.isposinf(s),y),'neginf':counts(np.isneginf(s),y),
       'zero_score':counts(s==0,y),'negative_score':counts(s<0,y),'auc_all':auc(y,s)}
    for k,m in masks.items():d[k]=counts(m,y)
    excluded=np.zeros(len(y),bool)
    for k,m in masks.items():
        if k in ['unmodelled_id','uncovered','first_per_id','insufficient_context']:excluded|=m
    d['defined_score_subset']=counts(~excluded,y);d['auc_defined_score_subset']=auc(y,s,~excluded)
    d['subset_caution']='Different evaluation population; a diagnostic, not a corrected replacement AUC.'
    return d
