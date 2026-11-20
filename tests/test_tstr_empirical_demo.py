"""Unit tests for the deliberately simple empirical TSTR demo generator."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from step3.run_tstr_empirical_demo import EmpiricalCANGenerator, VARIANTS


@pytest.fixture
def toy_benign():
    n = 800
    ids = np.resize(np.array([0x100, 0x200, 0x100, 0x300], dtype=np.int32), n)
    gaps = np.resize(np.array([0.001, 0.002, 0.001, 0.004]), n - 1)
    ts = np.concatenate([[10.0], 10.0 + np.cumsum(gaps)])
    pay = np.zeros((n, 8), dtype=np.uint8)
    index = np.arange(n, dtype=np.uint16)
    pay[:, 0] = (ids // 0x100) * 20
    pay[:, 1] = (pay[:, 0].astype(np.uint16) + index % 7).astype(np.uint8)
    pay[:, 2] = (index % 31).astype(np.uint8)
    return ts, ids, pay


def test_all_variants_are_deterministic_and_well_formed(toy_benign):
    generator = EmpiricalCANGenerator(block_size=32).fit(*toy_benign)
    for variant in VARIANTS.values():
        first = generator.sample(300, seed=17, variant=variant)
        second = generator.sample(300, seed=17, variant=variant)
        for left, right in zip(first, second):
            np.testing.assert_array_equal(left, right)
        ts, ids, pay = first
        assert ts.shape == (300,)
        assert ids.shape == (300,)
        assert pay.shape == (300, 8)
        assert pay.dtype == np.uint8
        assert np.all(np.diff(ts) >= 0)


def test_payload_faithful_samples_only_real_vectors_for_each_id(toy_benign):
    ts, ids, pay = toy_benign
    generator = EmpiricalCANGenerator(block_size=32).fit(ts, ids, pay)
    _, synth_ids, synth_pay = generator.sample(
        500, seed=23, variant=VARIANTS["payload_faithful"]
    )
    source = {
        int(cid): {tuple(row) for row in pay[ids == cid].tolist()}
        for cid in np.unique(ids)
    }
    assert all(
        tuple(row) in source[int(cid)] for cid, row in zip(synth_ids, synth_pay.tolist())
    )


def test_factorial_variants_share_the_expected_temporal_stream(toy_benign):
    generator = EmpiricalCANGenerator(block_size=32).fit(*toy_benign)
    low = generator.sample(250, seed=31, variant=VARIANTS["low_fidelity"])
    payload = generator.sample(250, seed=31, variant=VARIANTS["payload_faithful"])
    temporal = generator.sample(250, seed=31, variant=VARIANTS["temporal_faithful"])
    combined = generator.sample(250, seed=31, variant=VARIANTS["combined"])
    np.testing.assert_array_equal(low[0], payload[0])
    np.testing.assert_array_equal(low[1], payload[1])
    np.testing.assert_array_equal(temporal[0], combined[0])
    np.testing.assert_array_equal(temporal[1], combined[1])
