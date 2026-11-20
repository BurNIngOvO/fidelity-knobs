from diagnostic_common import np
from seam_adapters import *
from step2.main import TimingKSIDS,HybridIDS

def test_hybrid_mapping_and_phase():
    rng=np.random.default_rng(9);n=213;ts=np.cumsum(rng.exponential(.01,n));ids=rng.integers(0,8,n);pay=rng.integers(0,256,(n,8),dtype=np.uint8)
    model=HybridIDS(random_state=42);model.fit(ts,ids,pay)
    starts=list(range(0,n-49,25));x=model._extract_features_batch(ts,ids,pay,starts)
    for boundary in [100,103]:
        r=hybrid_constructs(model,ts,ids,pay,boundary,x)
        assert np.array_equal(r['concat'],model.score(ts,ids,pay,window_features=x))
        expected=np.r_[model.score(ts[:boundary],ids[:boundary],pay[:boundary]),model.score(ts[boundary:],ids[boundary:],pay[boundary:])]
        assert np.array_equal(r['restart'],expected)
        assert all(not(s<boundary<s+50) for s in starts if s not in r['details']['crossing_windows'])
        assert np.all(r['common_aligned']<=r['cover_concat'])

def test_ks_matches_native_with_nontrivial_per_id_context():
    rng=np.random.default_rng(11);n=701;ids=np.tile(np.arange(3),234)[:n];ts=np.cumsum(rng.exponential(.01,n))
    model=TimingKSIDS(window_size=30,stride=13);model.fit(ts[:390],ids[:390])
    r=ks_constructs(model,ts,ids,307)
    assert np.array_equal(r['concat'],model.score(ts,ids))
    assert np.array_equal(r['restart'],np.r_[model.score(ts[:307],ids[:307]),model.score(ts[307:],ids[307:])])
    assert not np.any(r['common_aligned']&r['bridge'])
    assert r['details']['crossing_per_id_intervals']==3
    assert len(r['details']['changed_anchors_after_bridge_removal'])>0
    # No boundary: the adapter must be exactly the native scorer.
    joined,_,_,_=ks_scores(model,ts,ids)
    assert np.array_equal(joined,model.score(ts,ids))

def test_unknown_id_defaults_retained_and_short_windows_flagged():
    ids=np.r_[np.zeros(40,dtype=int),np.ones(40,dtype=int),np.full(20,999)];ts=np.arange(len(ids),dtype=float)
    model=TimingKSIDS(window_size=20,stride=7);model.fit(ts[:80],ids[:80])
    r=ks_constructs(model,ts,ids,50)
    assert np.all(r['concat'][ids==999]==0)
    assert np.all(r['common_aligned'][ids==999])
    assert np.array_equal(r['concat'],model.score(ts,ids))

def test_ks_context_aligned_preserves_global_anchor_phase_and_uses_local_context():
    rng=np.random.default_rng(13);ids=np.tile(np.arange(2),601);ts=np.cumsum(rng.exponential(.01,len(ids)))
    model=TimingKSIDS(window_size=40,stride=17);model.fit(ts[:600],ids[:600])
    # Without an internal split the construction must equal the native scorer.
    s,support,bridge,details=ks_context_aligned(model,ts,ids,len(ids))
    assert np.array_equal(s,model.score(ts,ids)) and not bridge.any()
    boundary=607;s,support,bridge,details=ks_context_aligned(model,ts,ids,boundary)
    assert bridge.sum()==2 and np.all(s[bridge]==0)
    assert all(x.get('first_global_anchor',0)%17==0 or x.get('first_global_anchor')==599 for x in details)
    # Altering attack-side IATs must not change holdout-side contextual scores.
    changed=ts.copy();changed[boundary:]+=np.arange(len(ts)-boundary)*.1
    t,_,_,_=ks_context_aligned(model,changed,ids,boundary)
    assert np.array_equal(s[:boundary],t[:boundary])
    # Native full-stream centred contexts do respond across this boundary.
    assert not np.array_equal(model.score(ts,ids)[:boundary],model.score(changed,ids)[:boundary])
