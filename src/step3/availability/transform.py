"""Matched omissions from training records, without simulating CAN faults.

Both modes omit the same number of interior occurrences of every identifier.
The first and last occurrence of each identifier are protected, so matched
modes retain identical per-ID spans, counts, and mean inter-arrival times.
"""
from __future__ import annotations

from numbers import Integral, Real

import numpy as np

RNG_COMPONENT = 1096173897  # Availability namespace, separate from knob/drift keys.


def _ids(value):
    array = np.asarray(value)
    if array.ndim != 1 or not array.size:
        raise ValueError("CAN IDs must be a nonempty one-dimensional array")
    if not np.issubdtype(array.dtype, np.integer) or np.any(array < 0):
        raise ValueError("CAN IDs must be nonnegative integers")
    return array


def _groups(can_ids):
    """Yield each ID's occurrence indices in their original stream order."""
    order = np.argsort(can_ids, kind="stable")
    split = np.flatnonzero(can_ids[order][1:] != can_ids[order][:-1]) + 1
    for indices in np.split(order, split):
        yield int(can_ids[indices[0]]), indices


def omission_masks(can_ids, fraction, seed):
    """Return matched boolean keep masks for random and contiguous omissions.

    For ID i, omit min(floor(fraction * n_i), max(n_i - 2, 0)) frames.
    Contiguity refers to occurrences of that ID, not all bus frames. RNG keys
    are (seed, 1096173897, integer CAN ID, mode), with mode 0=random and
    1=contiguous.
    Fraction is absent from the key: omitted sets are nested as it increases.
    """
    can_ids = _ids(can_ids)
    if (not isinstance(fraction, Real) or isinstance(fraction, (bool, np.bool_))
            or not np.isfinite(fraction) or not 0 <= fraction <= 1):
        raise ValueError("fraction must be finite and between 0 and 1")
    if not isinstance(seed, Integral) or isinstance(seed, (bool, np.bool_)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    masks = {mode: np.ones(len(can_ids), dtype=bool) for mode in ("random", "contiguous")}
    for cid, indices in _groups(can_ids):
        interior = indices[1:-1]
        k = min(int(np.floor(float(fraction) * len(indices))), len(interior))
        if k == 0:
            continue
        rng = np.random.default_rng((int(seed), RNG_COMPONENT, cid, 0))
        masks["random"][rng.permutation(interior)[:k]] = False
        u = np.random.default_rng((int(seed), RNG_COMPONENT, cid, 1)).random()
        start = int(np.floor(u * (len(interior) - k + 1)))
        masks["contiguous"][interior[start:start + k]] = False
    return masks


def _train(value):
    if not isinstance(value, (tuple, list)) or len(value) != 4:
        raise ValueError("training data must contain timestamps, IDs, DLC, and payload")
    arrays = tuple(np.asarray(array) for array in value)
    ts, can_ids, dlc, payload = arrays
    _ids(can_ids)
    if (ts.ndim != 1 or dlc.ndim != 1 or payload.ndim != 2
            or payload.shape[1] == 0 or any(len(a) != len(can_ids) for a in arrays)):
        raise ValueError("training arrays must have aligned rows and valid shapes")
    if (not np.issubdtype(ts.dtype, np.number) or np.iscomplexobj(ts)
            or not np.all(np.isfinite(ts))):
        raise ValueError("timestamps must be finite real numbers")
    if np.any(ts[1:] < ts[:-1]):
        raise ValueError("timestamps must be nondecreasing")
    if payload.dtype.hasobject:
        raise ValueError("payload must not contain Python objects")
    return arrays


def _keep(value, size):
    keep = np.asarray(value)
    if keep.dtype != np.bool_ or keep.shape != (size,):
        raise ValueError("keep mask must be boolean and match the training row count")
    if not np.any(keep):
        raise ValueError("keep mask must retain at least one frame")
    return keep


def apply_mask(train_tuple, keep):
    """Copy retained rows of all four arrays; never retime or mutate frames."""
    train = _train(train_tuple)
    keep = _keep(keep, len(train[0]))
    return tuple(array[keep].copy() for array in train)


def _stats(ts, payload):
    ts = ts.astype(np.float64, copy=False)
    gaps = np.diff(ts)
    span = float(ts[-1] - ts[0])
    mean = float(np.mean(gaps)) if gaps.size else None
    std = float(np.std(gaps)) if gaps.size else None
    median = float(np.median(gaps)) if gaps.size else None
    # A raw fixed-width row view counts complete payloads without Python tuples.
    packed = np.ascontiguousarray(payload).view(
        np.dtype((np.void, payload.dtype.itemsize * payload.shape[1]))).ravel()
    above = int(np.count_nonzero(gaps > 10 * median)) if gaps.size else 0
    return {
        "count": int(len(ts)), "span_seconds": span,
        "rate_hz": float(len(ts) / span) if span > 0 else None,
        "zero_gap_count": int(np.count_nonzero(gaps == 0)),
        "zero_gap_fraction": float(np.mean(gaps == 0)) if gaps.size else None,
        "mean_iat": mean, "std_iat": std,
        "cv_iat": float(std / mean) if mean is not None and mean > 0 else None,
        "median_iat": median, "max_iat": float(np.max(gaps)) if gaps.size else None,
        "gaps_above_10x_median_count": above,
        "fraction_gaps_above_10x_median": float(above / len(gaps)) if gaps.size else None,
        "unique_payload_count": int(len(np.unique(packed))),
    }


def _timing_clip_counts(stats):
    """Mirror default fit guards in step2.main; all three retain zero IATs."""
    count = stats["count"]
    gaps = count - 1
    median = stats["median_iat"]
    candidates = stats["gaps_above_10x_median_count"]
    result = {}
    for probe, eligible, minimum in (("timing", count >= 10, 6),
                                     ("timing_ks", count >= 20, 11),
                                     ("timing_gmm", gaps >= 30, 30)):
        applies = (eligible and median is not None and median > 0
                   and gaps - candidates >= minimum)
        removed = candidates if applies else 0
        result[probe] = {"eligible_before_clipping": eligible,
                         "removed_iat_count": removed,
                         "retained_iat_count": gaps - removed if eligible else 0}
    return result


def diagnostics(train_original, train_changed, keep):
    """Describe omissions and reject data that do not match the supplied mask.

    IAT statistics include zero gaps and use population standard deviation.
    The 10x-median tail uses each stream's own median (including zero). Actual
    clipping also requires a positive median and a probe-specific count guard;
    default_timing_fit reports these default guards separately for every ID.
    Undefined rates/CVs and statistics for singleton IDs are null in JSON.
    """
    original, changed = _train(train_original), _train(train_changed)
    keep = _keep(keep, len(original[0]))
    if any(not np.array_equal(a[keep], b) for a, b in zip(original, changed)):
        raise ValueError("changed training data do not match the retained original rows")
    per_id = []
    for cid, indices in _groups(original[1]):
        retained = indices[keep[indices]]
        if not retained.size:
            raise ValueError("diagnostics require at least one retained occurrence of every ID")
        row = {
            "can_id": cid, "removed_count": int(len(indices) - len(retained)),
            "original": _stats(original[0][indices], original[3][indices]),
            "changed": _stats(original[0][retained], original[3][retained]),
            "endpoints_preserved": bool(keep[indices[0]] and keep[indices[-1]]),
        }
        row["default_timing_fit"] = {name: _timing_clip_counts(row[name])
                                     for name in ("original", "changed")}
        per_id.append(row)
    before, after = _stats(original[0], original[3]), _stats(changed[0], changed[3])
    result = {
        "original": before, "changed": after,
        "removed_count": int(np.count_nonzero(~keep)),
        "removed_fraction": float(np.mean(~keep)),
        "global_span_preserved": bool(keep[0] and keep[-1]),
        "per_id_counts_matched_to_mask": True, "per_id": per_id,
        "summary": {"id_count": len(per_id),
                    "all_id_endpoints_preserved": all(r["endpoints_preserved"] for r in per_id)},
        "definitions": {"rate_hz": "frame count / endpoint span in seconds",
                        "iat": "seconds; includes zeros; population standard deviation",
                        "tail": "fraction of gaps >10 times that stream/ID's median IAT",
                        "default_timing_fit": "All IATs (including zeros); clip only for median>0 and retained IAT count >=6/11/30 for Timing/KS/GMM; pre-fit frames >=10/20/31"},
    }
    for name in ("original", "changed"):
        fractions = [r[name]["fraction_gaps_above_10x_median"] for r in per_id
                     if r[name]["fraction_gaps_above_10x_median"] is not None]
        total_gaps = sum(max(r[name]["count"] - 1, 0) for r in per_id)
        total_above = sum(r[name]["gaps_above_10x_median_count"] for r in per_id)
        result["summary"][name] = {
            "mean_per_id_fraction_gaps_above_10x_median": float(np.mean(fractions)) if fractions else None,
            "max_per_id_fraction_gaps_above_10x_median": max(fractions) if fractions else None,
            "pooled_per_id_fraction_gaps_above_10x_median": total_above / total_gaps if total_gaps else None,
        }
    return result
