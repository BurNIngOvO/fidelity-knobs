"""Operator RNG keys and their provenance profiles (code audit 2026-09-24, plan v2 §2.3).

Two key conventions exist in the archive (CORE-02 / MG-01):

    legacy   (seed, knob_id, int(level * 100))            git 17836ae, used for the first five seeds
    current  (seed, knob_id, int(round(level * 10000)))   git b42e96a onwards, used for seeds added later

``legacy`` keeps Python's truncating ``int`` so archived rows reproduce bit-for-bit; ``make_rng``
warns when truncation and rounding disagree for a level (e.g. 0.29 -> 28 vs 29).

Profiles
--------
* ``"current"`` / ``"legacy"``: one rule for every cell (new experiments use ``current``).
* ``"reconstruction"``: ``configs/rng_reconstruction_2026-09.json`` — a per-cell table with an
  evidence status (``verified`` | ``inferred``) and its source. Cells absent from the table are
  ``unknown``: resolving them raises, so an unproven history is never silently assumed.
K3 draws nothing; its rule is reported as ``"none"``.
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

RULES = {
    "legacy": lambda level: int(level * 100),
    "current": lambda level: int(round(level * 10000)),
}
DETERMINISTIC_KNOBS = (3,)
PROFILE_DIR = Path(__file__).resolve().parents[2] / "configs"


def level_key(level, rule: str) -> int:
    if rule not in RULES:
        raise ValueError(f"unknown RNG rule {rule!r}; expected one of {sorted(RULES)}")
    k = RULES[rule](float(level))
    if rule == "legacy" and int(level * 100) != int(round(level * 100)):
        warnings.warn(f"legacy RNG key truncates level {level} to {k} (round would give "
                      f"{int(round(level * 100))}); this matches the archived behaviour")
    return k


def rng_key(seed: int, knob_id: int, level, rule: str) -> tuple:
    return (int(seed), int(knob_id), level_key(level, rule))


def make_rng(seed: int, knob_id: int, level, rule: str) -> np.random.Generator:
    """The operator generator for one cell; identical to the historical literals for each rule."""
    return np.random.default_rng(rng_key(seed, knob_id, level, rule))


@dataclass(frozen=True)
class Resolution:
    rule: str          # "legacy" | "current" | "none"
    evidence: str      # "verified" | "inferred" | "fixed" | "deterministic"
    source: str


class RngProfile:
    def __init__(self, name: str, entries=None, description: str = ""):
        self.name = name
        self.entries = list(entries or [])
        self.description = description

    def resolve(self, dataset: str, knob_id: int, seed: int) -> Resolution:
        if int(knob_id) in DETERMINISTIC_KNOBS:
            return Resolution("none", "deterministic", "K3 draws no random numbers")
        if self.name in RULES:
            return Resolution(self.name, "fixed", f"profile {self.name!r} applies one rule to every cell")
        for e in self.entries:
            if (e["dataset"] in ("*", dataset) and int(knob_id) in e["knobs"] and int(seed) in e["seeds"]):
                return Resolution(e["rule"], e["evidence"], e.get("source", ""))
        raise LookupError(
            f"RNG profile {self.name!r} has no evidence for (dataset={dataset}, knob={knob_id}, "
            f"seed={seed}); pass an explicit rule profile ('current' or 'legacy') for this cell")

    def rule_for(self, dataset: str, knob_id: int, seed: int) -> str:
        r = self.resolve(dataset, knob_id, seed)
        return "current" if r.rule == "none" else r.rule     # K3 needs a generator object anyway


def load_profile(name_or_path) -> RngProfile:
    if name_or_path in RULES:
        return RngProfile(str(name_or_path))
    p = Path(name_or_path)
    if not p.exists():
        cand = PROFILE_DIR / f"rng_{name_or_path}.json"
        cands = sorted(PROFILE_DIR.glob(f"rng_{name_or_path}*.json"))
        p = cand if cand.exists() else (cands[-1] if cands else p)
    if not p.exists():
        raise FileNotFoundError(f"RNG profile not found: {name_or_path}")
    spec = json.loads(p.read_text(encoding="utf-8"))
    for e in spec["cells"]:
        if e["rule"] not in RULES:
            raise ValueError(f"profile {p.name}: unknown rule {e['rule']!r}")
        if e["evidence"] not in ("verified", "inferred"):
            raise ValueError(f"profile {p.name}: evidence must be verified|inferred, got {e['evidence']!r}")
    prof = RngProfile(spec["name"], spec["cells"], spec.get("description", ""))
    prof.path = p
    return prof
