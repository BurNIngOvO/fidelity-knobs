"""Diagnostic constructs only; no production scorer or fitted state is changed."""
from diagnostic_common import np

def map_windows(n,starts,values,width):
    scores=np.zeros(n);diff=np.zeros(n+1,np.int32)
    starts=np.asarray(starts,dtype=np.int64);values=np.asarray(values)
    if len(starts):
        np.add.at(diff,starts,1);np.add.at(diff,starts+width,-1)
        for offset in range(width):np.maximum.at(scores,starts+offset,values)
    return scores,np.cumsum(diff[:-1])>0

def hybrid_constructs(model,ts,ids,pay,boundary,features):
    n=len(ts);w=model.window_size;stride=w//2;starts=np.arange(0,n-w+1,stride)
    cols=getattr(model,'FEATURE_SLICE',slice(0,22))
    x=np.nan_to_num(features[:,cols],nan=0.,posinf=1e10,neginf=-1e10)
    vals=-model.model.score_samples(x)
    joined,cover=map_windows(n,starts,vals,w)
    keep=~((starts<boundary)&(starts+w>boundary))
    aligned,acover=map_windows(n,starts[keep],vals[keep],w)
    if boundary%stride==0:
        restarted=aligned.copy();rcover=acover.copy();phase_same=True
    else:
        rstarts=np.r_[np.arange(0,boundary-w+1,stride),boundary+np.arange(0,n-boundary-w+1,stride)]
        rx=model._extract_features_batch(ts,ids,pay,rstarts.tolist())[:,cols]
        rx=np.nan_to_num(rx,nan=0.,posinf=1e10,neginf=-1e10)
        restarted,rcover=map_windows(n,rstarts,-model.model.score_samples(rx),w);phase_same=False
    return {'concat':joined,'aligned':aligned,'restart':restarted,'common_aligned':cover&acover,'common_restart':cover&rcover,
      'cover_concat':cover,'cover_aligned':acover,'cover_restart':rcover,
      'details':{'window_size':w,'stride':stride,'boundary':boundary,'boundary_mod_stride':boundary%stride,
        'crossing_windows':starts[~keep].tolist(),'restart_phase_same':phase_same,'negative_window_scores_before_zero_floor':int((vals<0).sum())}}

def per_id_bridge_frames(ids,boundary,modelled):
    bridge=np.zeros(len(ids),bool)
    for cid in modelled:
        ind=np.flatnonzero(ids==cid);q=np.searchsorted(ind,boundary)
        if 0<q<len(ind):bridge[ind[q]]=True
    return bridge

def gmm_constructs(model,ts,ids,boundary):
    joined=model.score(ts,ids)
    restarted=np.r_[model.score(ts[:boundary],ids[:boundary]),model.score(ts[boundary:],ids[boundary:])]
    bridge=per_id_bridge_frames(ids,boundary,model.id_gmms)
    aligned=joined.copy();aligned[bridge]=0.
    # Removing the one cross-boundary IAT is the only score dependency change.
    assert np.array_equal(aligned,restarted)
    common=~bridge
    return {'concat':joined,'aligned':aligned,'restart':restarted,'common_aligned':common,'common_restart':common.copy(),
      'bridge':bridge,'details':{'boundary':boundary,'crossing_per_id_intervals':int(bridge.sum()),'aligned_equals_restart':True}}

def ks_scores(model,ts,ids,boundary=None,remove_bridge=False):
    """Keep original global per-ID anchors, optionally remove only the seam IAT.

    Invalid original windows still use the native zero default. The support mask
    marks interpolated points only when their actual contributing anchors are valid.
    """
    n=len(ts);scores=np.zeros(n);supported=np.zeros(n,bool);bridge=np.zeros(n,bool);changed_anchors=[]
    half=model.window_size//2
    for cid,ref in model.id_train_iats.items():
        ind=np.flatnonzero(ids==cid)
        if len(ind)<3:continue
        iats=np.diff(ts[ind]);m=len(iats);stride=max(1,min(model.stride,m))
        anchors=list(range(0,m,stride))
        if anchors[-1]!=m-1:anchors.append(m-1)
        anchors=np.asarray(anchors);av=np.zeros(len(anchors));valid=np.zeros(len(anchors),bool)
        cut=None
        if boundary is not None:
            pos=int(np.searchsorted(ind,boundary))
            if 0<pos<len(ind):cut=pos-1;bridge[ind[pos]]=True
        for ai,pos in enumerate(anchors):
            lo=max(0,int(pos)-half);hi=min(m,int(pos)+half);win=iats[lo:hi]
            if remove_bridge and cut is not None and lo<=cut<hi:
                win=np.r_[iats[lo:cut],iats[cut+1:hi]]
                changed_anchors.append({'id':int(cid),'iat_anchor':int(pos),'affected_frame':int(ind[pos+1]),'n_context_iats':len(win)})
            if len(win)<5:continue
            av[ai]=model._ks_stat_fast(ref,win);valid[ai]=True
        positions=np.arange(m);scores[ind[1:]]=np.interp(positions,anchors,av)
        left=np.searchsorted(anchors,positions,side='right')-1;right=np.minimum(left+1,len(anchors)-1)
        ok=np.where(positions==anchors[left],valid[left],valid[left]&valid[right])
        supported[ind[1:]]=ok
    return scores,supported,bridge,changed_anchors

def ks_constructs(model,ts,ids,boundary):
    joined,support,bridge,_=ks_scores(model,ts,ids,boundary)
    aligned,asupport,abridge,changed=ks_scores(model,ts,ids,boundary,True)
    first,fs,_,_=ks_scores(model,ts[:boundary],ids[:boundary])
    last,ls,_,_=ks_scores(model,ts[boundary:],ids[boundary:])
    restarted=np.r_[first,last];rsupport=np.r_[fs,ls]
    # Keep frames whose default/support status agrees. Unmodelled IDs with the
    # same explicit zero default in both constructs remain in the fixed task.
    common_aligned=~(support^asupport)&~bridge
    common_restart=~(support^rsupport)&~bridge
    return {'concat':joined,'aligned':aligned,'restart':restarted,'common_aligned':common_aligned,'common_restart':common_restart,
      'bridge':bridge,'support_concat':support,'support_aligned':asupport,'support_restart':rsupport,
      'details':{'boundary':boundary,'window_size_in_iats':model.window_size,'anchor_stride_in_iats':model.stride,
        'changed_anchors_after_bridge_removal':changed,'crossing_per_id_intervals':int(bridge.sum()),
        'support_policy':'Exclude crossing-IAT frame and support/default disagreements; unchanged explicit default frames remain. Restart may change per-ID anchor phases and centred contexts.'}}

def ks_context_aligned(model,ts,ids,boundary):
    """Split centred contexts and interpolation, keeping global per-ID anchors.

    No anchor grid is restarted. At each segment edge, context is truncated;
    np.interp uses the nearest available in-segment anchor for edge extrapolation.
    A segment with no retained global anchor has no supported score. The bridge
    IAT is omitted and its receiving frame retains zero.
    """
    n=len(ts);scores=np.zeros(n);supported=np.zeros(n,bool);bridge=np.zeros(n,bool);details=[]
    half=model.window_size//2
    for cid,ref in model.id_train_iats.items():
        ind=np.flatnonzero(ids==cid)
        if len(ind)<3:continue
        iats=np.diff(ts[ind]);m=len(iats);stride=max(1,min(model.stride,m))
        anchors=list(range(0,m,stride))
        if anchors[-1]!=m-1:anchors.append(m-1)
        anchors=np.asarray(anchors);split=int(np.searchsorted(ind,boundary));cut=split-1
        segments=[(0,m)]
        if 0<split<len(ind):
            bridge[ind[split]]=True;segments=[(0,cut),(cut+1,m)]
        for lower,upper in segments:
            if upper<=lower:continue
            a=anchors[(anchors>=lower)&(anchors<upper)];positions=np.arange(lower,upper)
            if len(a)==0:
                details.append({'id':int(cid),'iat_range':[lower,upper],'global_anchor_count':0});continue
            values=np.zeros(len(a));valid=np.zeros(len(a),bool)
            for j,pos in enumerate(a):
                lo=max(lower,int(pos)-half);hi=min(upper,int(pos)+half);window=iats[lo:hi]
                if len(window)<5:continue
                values[j]=model._ks_stat_fast(ref,window);valid[j]=True
            scores[ind[positions+1]]=np.interp(positions,a,values)
            left=np.clip(np.searchsorted(a,positions,side='right')-1,0,len(a)-1)
            right=np.clip(np.searchsorted(a,positions,side='left'),0,len(a)-1)
            supported[ind[positions+1]]=valid[left]&valid[right]
            details.append({'id':int(cid),'iat_range':[lower,upper],'global_anchor_count':len(a),'first_global_anchor':int(a[0]),'last_global_anchor':int(a[-1]),'context_truncated_at_segment':len(segments)>1})
    return scores,supported,bridge,details
