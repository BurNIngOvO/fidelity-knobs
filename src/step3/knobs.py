"""
Step 3 — Fidelity Knob Degradation Functions
=============================================

Each function is a **pure numpy transform**: takes arrays + level + RNG,
returns degraded copies.  No dataset awareness, no skip logic.

level semantics:
    0.0 = identity (no degradation, return exact copy)
    1.0 = maximum degradation
"""

import numpy as np


# ============================================================================
# Knob 1: Timing Jitter Injection
# ============================================================================
def apply_timing_jitter(timestamps, can_ids, level, rng,
                        max_sigma_multiplier=30.0):
    """Jitter the stream's consecutive-frame intervals, with a per-ID noise scale.

    Implemented mechanism (what the code below does; audit 2026-09-24, A-09 -- the
    previous docstring described a per-ID IAT operator, which this is not):

    1. Per-ID scale: for every CAN ID, the standard deviation of that ID's own
       inter-arrival times, after dropping IATs above 10x the ID's median
       (recording-gap clipping) when more than five remain; floor 1e-9.
    2. The perturbed quantities are the *global* adjacent-message intervals
       ``iats = diff(timestamps)`` -- the gap between each frame and the next frame
       on the bus, whatever their IDs. Each interval is selected independently with
       probability ``level`` (probability axis).
    3. A selected interval i receives Gaussian noise N(0, sigma_i) with
       ``sigma_i = level * max_sigma_multiplier * std_ID(frame i+1)``, i.e. the
       per-ID scale of the *following* frame's CAN ID (amplitude axis). IDs without
       statistics get sigma 1e-9 (effectively no jitter). At level 1.0 with the
       default multiplier every interval is jittered with sigma = 30 x that scale.
    4. Negative intervals are clamped to zero (intervals can collapse to exact
       zeros), timestamps are rebuilt by cumulative sum from the first timestamp, and
       monotonicity is enforced by a running maximum.

    Consequences (measured in the manuscript's K1 duration diagnostics): because
    the noise is clamped, the recording duration grows with the level, the fraction
    of zero-length intervals rises, and per-ID IAT distributions change only
    indirectly through the global intervals. Frame order, IDs and payloads are
    untouched.

    Parameters
    ----------
    timestamps            : ndarray[float64]   (N,)  — sorted ascending
    can_ids               : ndarray[int32]     (N,)
    level                 : float              0.0–1.0
    rng                   : np.random.Generator
    max_sigma_multiplier  : float              noise at level=1.0 is this many sigma
                                               (default 30.0)

    Returns
    -------
    degraded_ts : ndarray[float64]  (N,)  — still sorted ascending
    """
    if not (0.0 <= level <= 1.0):
        raise ValueError(f"level must be in [0.0, 1.0], got {level}")
    if level <= 0.0:
        return timestamps.copy()

    n = len(timestamps)
    if n < 2:
        return timestamps.copy()

    # --- per-ID IAT statistics (with gap-clipping: ignore > 10x median) ---
    id_std = {}                          # can_id -> std(IAT)
    id_last_ts = {}
    id_iats = {}                         # can_id -> list of IATs

    for i in range(n):
        cid = int(can_ids[i])
        if cid in id_last_ts:
            iat = timestamps[i] - id_last_ts[cid]
            id_iats.setdefault(cid, []).append(iat)
        id_last_ts[cid] = timestamps[i]

    for cid, iats in id_iats.items():
        arr = np.array(iats)
        median = np.median(arr)
        if median > 0:
            clipped = arr[arr <= 10.0 * median]
            if len(clipped) > 5:
                arr = clipped
        id_std[cid] = max(float(np.std(arr)), 1e-9)

    # --- build IATs, jitter, reconstruct ---
    iats = np.diff(timestamps)                       # (N-1,)
    mask = rng.random(len(iats)) < level             # probability axis

    # Amplitude axis: noise grows with level
    sigma_scale = level * max_sigma_multiplier        # e.g. level=0.5 -> 15x sigma

    # per-frame noise magnitude = sigma_scale * per-ID std of the *next* frame's CAN ID.
    # IDs not seen in training get sigma=1e-9 (effectively no jitter).  This is
    # intentional: we only degrade IDs present in benign training data, since
    # unseen IDs have no IAT statistics to perturb meaningfully.
    noise_sigma = np.array([id_std.get(int(can_ids[i + 1]), 1e-9)
                            for i in range(len(iats))])
    noise = rng.normal(0.0, sigma_scale * noise_sigma)
    iats[mask] += noise[mask]

    # clamp IATs to non-negative
    np.maximum(iats, 0.0, out=iats)

    # reconstruct timestamps
    degraded = np.empty(n, dtype=np.float64)
    degraded[0] = timestamps[0]
    np.cumsum(iats, out=degraded[1:])
    degraded[1:] += degraded[0]

    # enforce strict monotonicity (in case clamp collapsed some)
    np.maximum.accumulate(degraded, out=degraded)

    return degraded


# ============================================================================
# Knob 2: ID Scheduling Permutation  (local frame-order shuffle)
# ============================================================================
def apply_id_permutation(timestamps, can_ids, dlcs, payloads,
                         level, rng, window_s=0.05):
    """Shuffle frame ordering within time-based windows.

    Within each non-overlapping window of ``window_s`` seconds,
    ``int(level * W)`` frames are randomly selected and their positions
    are shuffled.  *Timestamps stay in place* — only the content (ID,
    DLC, payload) is re-assigned to different timestamp slots within the
    window.  This preserves (ID ↔ payload) binding per frame while
    destroying ID transition ordering.

    Parameters
    ----------
    timestamps : ndarray[float64]   (N,)
    can_ids    : ndarray[int32]     (N,)
    dlcs       : ndarray[int8]      (N,)
    payloads   : ndarray[uint8]     (N, 8)
    level      : float              0.0–1.0
    rng        : np.random.Generator
    window_s   : float              window size in seconds (default 50 ms)

    Returns
    -------
    (deg_ts, deg_ids, deg_dlcs, deg_pay)
        Timestamps are unchanged; IDs / DLCs / payloads are reordered.
    """
    if not (0.0 <= level <= 1.0):
        raise ValueError(f"level must be in [0.0, 1.0], got {level}")
    if level <= 0.0:
        return (timestamps.copy(), can_ids.copy(),
                dlcs.copy(), payloads.copy())

    n = len(timestamps)
    if n < 2:
        return (timestamps.copy(), can_ids.copy(),
                dlcs.copy(), payloads.copy())

    deg_ids = can_ids.copy()
    deg_dlcs = dlcs.copy()
    deg_pay = payloads.copy()

    # --- partition frames into time-based windows ---
    t0 = timestamps[0]
    win_start = 0
    while win_start < n:
        win_end_ts = timestamps[win_start] + window_s
        win_end = int(np.searchsorted(timestamps, win_end_ts, side="right"))
        win_end = max(win_end, win_start + 1)           # at least 1 frame
        w = win_end - win_start

        # number of frames to shuffle in this window
        k = int(round(level * w))
        if k >= 2:
            # pick k positions, shuffle their content
            idx = rng.choice(w, size=k, replace=False) + win_start
            perm = rng.permutation(k)
            idx_perm = idx[perm]

            # swap content at selected positions
            deg_ids[idx] = deg_ids[idx_perm]
            deg_dlcs[idx] = deg_dlcs[idx_perm]
            deg_pay[idx] = deg_pay[idx_perm]

        win_start = win_end

    return (timestamps.copy(), deg_ids, deg_dlcs, deg_pay)


# ============================================================================
# Knob 3: Burst-Structure Ablation
# ============================================================================
def apply_burst_ablation(timestamps, can_ids, level, rng,
                         burst_threshold_us=50.0):
    """Spread intra-burst IATs toward the non-burst regime.

    Burst frames are those whose IAT < ``burst_threshold_us`` µs.
    Each burst IAT is linearly interpolated toward the per-ID median
    *non-burst* IAT:

        new_iat = orig_iat * (1 - level) + target_iat * level

    Parameters
    ----------
    timestamps         : ndarray[float64] (N,)
    can_ids            : ndarray[int32]   (N,)
    level              : float  0.0–1.0
    rng                : np.random.Generator  (unused — kept for API uniformity)
    burst_threshold_us : float  threshold in microseconds

    Returns
    -------
    degraded_ts : ndarray[float64] (N,)
    """
    if not (0.0 <= level <= 1.0):
        raise ValueError(f"level must be in [0.0, 1.0], got {level}")
    if level <= 0.0:
        return timestamps.copy()

    n = len(timestamps)
    if n < 2:
        return timestamps.copy()

    burst_threshold_s = burst_threshold_us * 1e-6
    iats = np.diff(timestamps)                    # (N-1,)

    # --- per-ID median non-burst IAT (the "target" for spreading) ---
    id_target = {}
    id_last_ts = {}
    id_non_burst_iats = {}

    for i in range(n):
        cid = int(can_ids[i])
        if cid in id_last_ts:
            iat = timestamps[i] - id_last_ts[cid]
            if iat >= burst_threshold_s:
                id_non_burst_iats.setdefault(cid, []).append(iat)
        id_last_ts[cid] = timestamps[i]

    # compute per-ID target; fallback to global median non-burst IAT.
    # IDs with only-burst frames (no non-burst IATs) will use the global
    # fallback — this is intentional but means K3 under-ablates bursts for
    # those IDs since the global median may not reflect their true non-burst
    # spacing.
    all_non_burst = []
    for v in id_non_burst_iats.values():
        all_non_burst.extend(v)
    global_target = float(np.median(all_non_burst)) if all_non_burst else 1e-3

    # Count IDs that lack non-burst IATs (will use global fallback)
    all_cids = set(int(c) for c in can_ids)
    burst_only_cids = all_cids - set(id_non_burst_iats.keys())
    if burst_only_cids:
        import warnings
        warnings.warn(
            f"K3 burst ablation: {len(burst_only_cids)} CAN ID(s) have no "
            f"non-burst IATs — using global median target ({global_target:.6f}s)"
        )

    for cid, vals in id_non_burst_iats.items():
        id_target[cid] = float(np.median(vals))

    # --- interpolate burst IATs ---
    burst_mask = iats < burst_threshold_s
    for i in np.where(burst_mask)[0]:
        cid_next = int(can_ids[i + 1])
        target = id_target.get(cid_next, global_target)
        iats[i] = iats[i] * (1.0 - level) + target * level

    # reconstruct
    degraded = np.empty(n, dtype=np.float64)
    degraded[0] = timestamps[0]
    np.cumsum(iats, out=degraded[1:])
    degraded[1:] += degraded[0]
    np.maximum.accumulate(degraded, out=degraded)

    return degraded


# ============================================================================
# Knob 4: Payload Degradation
# ============================================================================
def apply_payload_degradation(payloads, level, rng):
    """Replace payload bytes with uniform random values.

    For fraction ``level`` of frames (randomly selected), all 8 bytes
    are replaced with values drawn from U{0, …, 255}.

    Parameters
    ----------
    payloads : ndarray[uint8] (N, 8)
    level    : float  0.0–1.0
    rng      : np.random.Generator

    Returns
    -------
    degraded_pay : ndarray[uint8] (N, 8)
    """
    if not (0.0 <= level <= 1.0):
        raise ValueError(f"level must be in [0.0, 1.0], got {level}")
    if level <= 0.0:
        return payloads.copy()

    n = len(payloads)
    degraded = payloads.copy()
    mask = rng.random(n) < level
    k = int(mask.sum())
    if k > 0:
        degraded[mask] = rng.integers(0, 256, size=(k, 8), dtype=np.uint8)
    return degraded


# ============================================================================
# Knob 4-partial: Per-Byte Payload Degradation  (supplementary variant)
# ============================================================================
def apply_payload_degradation_partial(payloads, level, rng):
    """Replace individual payload bytes with uniform random values.

    Supplementary variant of Knob 4 (``apply_payload_degradation``).
    Unlike the original, which replaces *all 8 bytes* of selected frames,
    this variant independently replaces *each byte position* with
    probability ``level``.  This preserves partial field structure at
    intermediate degradation levels.

    At level=0, no bytes change (identity).
    At level=1, every byte of every frame is replaced — matching K4-full
    in distribution (uniform U{0,…,255}), though with per-byte rather
    than per-frame randomization.

    Parameters
    ----------
    payloads : ndarray[uint8] (N, 8)
    level    : float  0.0–1.0
    rng      : np.random.Generator

    Returns
    -------
    degraded_pay : ndarray[uint8] (N, 8)
    """
    if not (0.0 <= level <= 1.0):
        raise ValueError(f"level must be in [0.0, 1.0], got {level}")
    if level <= 0.0:
        return payloads.copy()

    n, ncols = payloads.shape
    degraded = payloads.copy()

    # Per-byte replacement mask: each byte independently flipped
    mask = rng.random((n, ncols)) < level
    k = int(mask.sum())
    if k > 0:
        degraded[mask] = rng.integers(0, 256, size=k, dtype=np.uint8)
    return degraded


# ============================================================================
# Knob 5: Cross-Signal Decorrelation
# ============================================================================
def apply_cross_signal_decorrelation(payloads, can_ids, level, rng):
    """Destroy temporal payload correlations while preserving marginals.

    For fraction ``level`` of frames, each byte is independently sampled
    from the per-ID, per-byte empirical distribution built from the
    entire input array.

    Parameters
    ----------
    payloads : ndarray[uint8] (N, 8)
    can_ids  : ndarray[int32] (N,)
    level    : float  0.0–1.0
    rng      : np.random.Generator

    Returns
    -------
    degraded_pay : ndarray[uint8] (N, 8)
    """
    if not (0.0 <= level <= 1.0):
        raise ValueError(f"level must be in [0.0, 1.0], got {level}")
    if level <= 0.0:
        return payloads.copy()

    n = len(payloads)
    degraded = payloads.copy()

    # --- build per-ID per-byte empirical CDFs ---
    # For each (cid, byte_pos) store the sorted array of observed values
    # (with repetitions, so sampling from it reproduces the empirical dist.)
    id_indices = {}                  # cid -> list of row indices
    for i in range(n):
        id_indices.setdefault(int(can_ids[i]), []).append(i)

    id_byte_pool = {}                # (cid, byte_pos) -> ndarray of values
    for cid, indices in id_indices.items():
        pay_subset = payloads[indices]           # (k, 8) uint8
        for b in range(8):
            id_byte_pool[(cid, b)] = pay_subset[:, b]

    # --- apply decorrelation ---
    mask = rng.random(n) < level
    for i in np.where(mask)[0]:
        cid = int(can_ids[i])
        for b in range(8):
            pool = id_byte_pool.get((cid, b))
            if pool is not None and len(pool) > 0:
                degraded[i, b] = rng.choice(pool)
            # else: leave original value (shouldn't happen for training data)

    return degraded


# ============================================================================
# Knob 4-drift: Smooth Payload (Signal) Drift  (supplementary variant, 2026-09)
# ============================================================================
def apply_payload_drift(payloads, can_ids, timestamps, level, rng,
                        period_range_s=(5.0, 30.0)):
    """Add a slowly varying, bounded offset to every non-constant payload byte.

    Supplementary, graded counterpart of Knob 4. Where K4 replaces whole
    payloads with uniform noise (a worst-case bound), this operator models
    *signal drift*: a miscalibrated or slowly biased sensor/ECU whose encoded
    values wander smoothly around the true trajectory while byte-level
    structure (field positions, constant bytes, temporal smoothness,
    approximate ranges) is preserved. Without a DBC the byte is the signal
    proxy, so every byte position that varies within an ID is treated as a
    signal carrier; constant bytes are left untouched.

    For each (CAN ID, byte position j) with non-zero range r_j in ``payloads``
    the offset is

        d_j(t) = level * r_j * sin(2*pi * t / T_j + phi_j)

    with a period T_j drawn uniformly from ``period_range_s`` seconds and a
    random phase, evaluated at each frame's timestamp t; the result is
    rounded and clipped to [0, 255]. ``level`` therefore scales the drift
    amplitude from 0 (identity) to the byte's full observed dynamic range.
    Frame count, order, timestamps and identifiers are unchanged.

    Parameters
    ----------
    payloads   : ndarray[uint8] (N, 8)
    can_ids    : ndarray[int]   (N,)
    timestamps : ndarray[float] (N,)  seconds
    level      : float  0.0–1.0
    rng        : np.random.Generator
    period_range_s : (float, float)  drift period bounds in seconds

    Returns
    -------
    degraded_pay : ndarray[uint8] (N, 8)
    """
    if not (0.0 <= level <= 1.0):
        raise ValueError(f"level must be in [0.0, 1.0], got {level}")
    if level <= 0.0:
        return payloads.copy()

    out = payloads.astype(np.float64)
    t_rel = timestamps.astype(np.float64) - float(timestamps[0])
    for cid in np.unique(can_ids):
        rows = np.where(can_ids == cid)[0]
        pay = payloads[rows].astype(np.float64)
        byte_range = pay.max(axis=0) - pay.min(axis=0)
        for j in np.where(byte_range > 0)[0]:
            period = rng.uniform(*period_range_s)
            phase = rng.uniform(0.0, 2.0 * np.pi)
            offset = level * byte_range[j] * np.sin(2.0 * np.pi * t_rel[rows] / period + phase)
            out[rows, j] = pay[:, j] + offset
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)
