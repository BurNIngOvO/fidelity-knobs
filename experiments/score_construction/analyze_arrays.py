"""Audit an explicitly supplied label/raw-error/score NPZ without loading a model.

Required arrays: y_true, raw_error, score. Optional: covered and default masks
unmodelled_id/uncovered/first_per_id/insufficient_context. No arrays are shipped
or inferred. Raw and clipped AUCs share the supplied binary-label population.
"""
from pathlib import Path
import argparse,hashlib,json,sys
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0,str(Path(__file__).with_name('original')))
from score_metrics import tie_summary
from default_decomposition import decompose_default_auc


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--train-error-mean',type=float);p.add_argument('--train-error-std',type=float)
    a=p.parse_args()
    if a.output.exists():p.error('Preserve old reports; output must be a new file')
    with np.load(a.input,allow_pickle=False) as z:
        y,raw,score=(np.asarray(z[k]) for k in ['y_true','raw_error','score'])
        if any(x.ndim!=1 or x.shape!=y.shape for x in [y,raw,score]):p.error('All arrays must be one-dimensional and aligned')
        if set(np.unique(y))!={0,1}:p.error('Exactly the two binary classes 0/1 are required')
        if not np.isfinite(raw).all() or not np.isfinite(score).all():p.error('Non-finite scores require producer diagnosis, not imputation')
        report={'input':str(a.input.resolve()),'input_sha256':hashlib.sha256(a.input.read_bytes()).hexdigest(),
          'frames':len(y),'positive':int((y==1).sum()),'negative':int((y==0).sum()),
          'auc_raw':float(roc_auc_score(y,raw)),'auc_score':float(roc_auc_score(y,score)),
          'raw_ties':tie_summary(y,raw),'score_ties':tie_summary(y,score),
          'score_zero':int((score==0).sum()),'score_one':int((score==1).sum()),
          'boundary':'Same supplied population; arithmetic audit only, no fitted-state or historical-score identity claim.'}
        if (a.train_error_mean is None)!=(a.train_error_std is None):p.error('Supply both training normalisation values')
        if a.train_error_mean is not None:
            if not np.isfinite([a.train_error_mean,a.train_error_std]).all() or a.train_error_std<0:p.error('Invalid training normalisation')
            reconstructed=np.clip((raw-a.train_error_mean)/max(3*a.train_error_std,1e-9),0,1)
            if 'covered' in z:
                covered=np.asarray(z['covered'],dtype=bool)
                if covered.shape!=y.shape:p.error('Coverage must align with labels')
                reconstructed=np.where(covered,reconstructed,0.)
            report['clipped_reconstruction_exact']=bool(np.array_equal(reconstructed,score))
        masks={k:np.asarray(z[k],dtype=bool) for k in ['unmodelled_id','uncovered','first_per_id','insufficient_context'] if k in z}
        if masks:
            if any(m.shape!=y.shape for m in masks.values()):p.error('Default masks must align')
            default=np.logical_or.reduce(list(masks.values()));known=~default
            auc_known=float(roc_auc_score(y[known],score[known])) if len(np.unique(y[known]))==2 else None
            report['default_pair_decomposition']=decompose_default_auc(y,score,masks,auc_known,report['auc_score'])
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps({'auc_raw':report['auc_raw'],'auc_score':report['auc_score'],'frames':len(y)}))


if __name__=='__main__':raise SystemExit(main())
