"""Original score-mask and tie-count computations."""
import numpy as np

def masks_primary(name,model,trainids,ids,cover=None,support=None):
    unknown=~np.isin(ids,np.unique(trainids));m={'unknown_training_id':unknown}
    if name in ['timing_gmm','timing_ks']:
        keys=model.id_gmms if name=='timing_gmm' else model.id_train_iats
        unmodelled=~np.isin(ids,list(keys));first=np.zeros(len(ids),bool)
        _,where=np.unique(ids,return_index=True);first[where]=True
        m.update(unmodelled_id=unmodelled,first_per_id=first)
        if support is not None:m['insufficient_context']=(~support)&~unmodelled&~first
    if cover is not None:m['uncovered']=~cover
    return m

def tie_summary(y,s):
    unique,inverse,c=np.unique(s,return_inverse=True,return_counts=True)
    pos=np.bincount(inverse,weights=(y==1).astype(np.int8),minlength=len(unique)).astype(np.int64)
    neg=c.astype(np.int64)-pos
    return {'unique_scores':len(unique),'frames_in_tie_groups':int(c[c>1].sum()),'positive_negative_tied_pairs':int(np.sum(pos*neg))}
