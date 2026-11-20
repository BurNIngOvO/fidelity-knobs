"""Original same-task default-score AUC decomposition."""
from diagnostic_common import np,counts,auc

def decompose_default_auc(y,s,masks,auc_known,auc_all):
    default=np.zeros(len(y),bool)
    for key,m in masks.items():
        if key in ['unmodelled_id','uncovered','first_per_id','insufficient_context']:default|=m
    np_=int((y==1).sum());nn=int((y==0).sum());dp=(y==1)&default;dn=(y==0)&default;kp=(y==1)&~default;kn=(y==0)&~default
    zero=bool(np.all(s[default]==0));rows=[]
    for label,pm,nm in [('scored_positive/scored_negative',kp,kn),('default_positive/scored_negative',dp,kn),('scored_positive/default_negative',kp,dn),('default_positive/default_negative',dp,dn)]:
        pcount=int(pm.sum());ncount=int(nm.sum());weight=pcount*ncount/(np_*nn)
        a=None
        if weight:
            if label=='scored_positive/scored_negative':a=auc_known
            elif zero and label=='default_positive/scored_negative':a=float(np.mean(s[nm]<0)+.5*np.mean(s[nm]==0))
            elif zero and label=='scored_positive/default_negative':a=float(np.mean(s[pm]>0)+.5*np.mean(s[pm]==0))
            elif zero:a=.5
            else:a=auc(np.r_[np.ones(pcount),np.zeros(ncount)],np.r_[s[pm],s[nm]])
        rows.append({'stratum':label,'positive_frames':pcount,'negative_frames':ncount,'pair_weight':weight,'conditional_pair_AUC':a,'weighted_contribution':0. if weight==0 else weight*a})
    rebuilt=sum(x['weighted_contribution'] for x in rows)
    assert abs(rebuilt-auc_all)<1e-12,(rebuilt,auc_all)
    return {'default_counts':counts(default,y),'all_default_scores_zero':zero,'strata':rows,'reconstructed_AUC':rebuilt,'residual':rebuilt-auc_all,
      'interpretation':'Exact pairwise decomposition on the same task; support-subset AUC alone has a different population. This is attribution of AUC terms, not replacement of the default score.'}
