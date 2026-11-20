"""Phase 2.3 — RNG key rules and provenance profiles (plan v2 §2.3; CORE-02, MG-01, CP-03)."""
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from step3 import rng  # noqa: E402

GRID_LEVELS = [0.0, 0.25, 0.5, 0.75, 1.0]
FINE_LEVELS = [0.05, 0.10, 0.15, 0.20, 0.30, 0.35, 0.40, 0.45]


@pytest.mark.parametrize("level", GRID_LEVELS + FINE_LEVELS)
def test_keys_equal_the_historical_literals(level):
    for seed, knob in [(42, 1), (2048, 4), (7777, 5)]:
        assert rng.rng_key(seed, knob, level, "legacy") == (seed, knob, int(level * 100))
        assert rng.rng_key(seed, knob, level, "current") == (seed, knob, int(round(level * 10000)))


def test_generators_draw_like_the_literals():
    a = rng.make_rng(42, 1, 0.25, "legacy").random(5)
    b = np.random.default_rng((42, 1, int(0.25 * 100))).random(5)
    np.testing.assert_array_equal(a, b)
    c = rng.make_rng(42, 1, 0.25, "current").random(5)
    d = np.random.default_rng((42, 1, int(round(0.25 * 10000)))).random(5)
    np.testing.assert_array_equal(c, d)
    assert not np.array_equal(a, c)          # the two rules really differ


def test_legacy_truncation_warns_only_when_it_matters():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rng.level_key(0.25, "legacy")
    with pytest.warns(UserWarning, match="truncates"):
        assert rng.level_key(0.29, "legacy") == 28


def test_fixed_profiles_and_k3():
    cur = rng.load_profile("current")
    assert cur.resolve("car_hacking", 1, 42).rule == "current"
    assert cur.resolve("mirgu", 3, 42).rule == "none"
    assert cur.rule_for("mirgu", 3, 42) == "current"
    assert rng.load_profile("legacy").resolve("road", 4, 1024).rule == "legacy"


def test_reconstruction_profile_evidence():
    prof = rng.load_profile("reconstruction")
    assert prof.name == "reconstruction_2026-09"
    r = prof.resolve("car_hacking", 1, 42)
    assert (r.rule, r.evidence) == ("legacy", "verified")
    r = prof.resolve("car_hacking", 1, 2048)
    assert (r.rule, r.evidence) == ("current", "verified")
    r = prof.resolve("car_hacking", 4, 123)
    assert (r.rule, r.evidence) == ("legacy", "inferred")
    r = prof.resolve("mirgu", 5, 7777)
    assert (r.rule, r.evidence) == ("current", "inferred")
    r = prof.resolve("road", 2, 1024)
    assert (r.rule, r.evidence) == ("legacy", "inferred")
    assert prof.resolve("road", 3, 42).evidence == "deterministic"
    with pytest.raises(LookupError, match="no evidence"):
        prof.resolve("road", 1, 2048)             # ROAD never had the added seeds
    with pytest.raises(LookupError):
        prof.resolve("car_hacking", 1, 9999)


def test_unknown_rule_rejected():
    with pytest.raises(ValueError):
        rng.level_key(0.5, "x100")
    with pytest.raises(FileNotFoundError):
        rng.load_profile("no_such_profile")
