"""
Step 3 — Shared Constants
=========================

Single source of truth for baseline names, knob definitions, colour palettes,
dataset metadata, and other constants used across Step 3 modules.

Consumed by: main.py, analysis.py, plots.py, gen_v4_comparison_plots.py, utils.py
"""

from pathlib import Path

# Code audit 2026-09-24 (plan v2 Phase 1.3): importing core.paths installs the frozen-archive
# write guard; every module that loads these constants is therefore protected.
try:
    import core.paths  # noqa: F401
except ImportError:  # constants must stay importable from reproduce.sh's minimal path
    pass

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OUTPUTS_ROOT = PROJECT_ROOT / "outputs"
# Everything produced for the TVT revision round (2026-09) lives here; the
# archived main-grid files under outputs/{dataset}/step3_v4 are never modified.
REVIEWER_ROOT = OUTPUTS_ROOT / "reviewer"

# ---------------------------------------------------------------------------
# Degradation levels
# ---------------------------------------------------------------------------
DEFAULT_LEVELS = [0.0, 0.25, 0.5, 0.75, 1.0]

# ---------------------------------------------------------------------------
# Random seeds
# ---------------------------------------------------------------------------
DEFAULT_SEEDS = [42, 123, 456]
DEFAULT_SEEDS_V4 = [42, 123, 456, 789, 1024, 2048, 3333, 4096, 5555, 7777]

# ROAD uses a reduced seed set because 7 of 10 baselines achieve AUC_0 < 0.55
# on ROAD (near-random), which limits the interpretive value of additional
# seeds — see §3.5 of the manuscript and `outputs/paper_figures/v4_baseline_auc0_table.tex`.
# This must match the ROAD seeds actually used to produce
# `outputs/road/step3_v4/step3_checkpoint.jsonl`.
ROAD_SEEDS_V4 = DEFAULT_SEEDS_V4[:5]

# ---------------------------------------------------------------------------
# Baseline names
# ---------------------------------------------------------------------------
BASELINE_NAMES_V3 = ["timing", "sequence", "payload", "hybrid"]
BASELINE_NAMES_V4_ONLY = [
    "hybrid_timing", "hybrid_frequency", "hybrid_payload", "payload_pct",
    "timing_ks", "timing_gmm",
]
BASELINE_NAMES_V4 = BASELINE_NAMES_V3 + BASELINE_NAMES_V4_ONLY

# Short labels for heatmap axes (same order as BASELINE_NAMES_V4)
BASELINE_SHORT_V4 = [
    "timing", "seq", "payload", "hybrid",
    "h_time", "h_freq", "h_payl", "pay_pct",
    "t_ks", "t_gmm",
]
assert len(BASELINE_NAMES_V4) == len(BASELINE_SHORT_V4), (
    f"BASELINE_NAMES_V4 ({len(BASELINE_NAMES_V4)}) and "
    f"BASELINE_SHORT_V4 ({len(BASELINE_SHORT_V4)}) must have the same length"
)

# Display names for paper/figures
BASELINE_DISPLAY = {
    "timing":           "TimingIDS",
    "sequence":         "SequenceIDS",
    "payload":          "PayloadIDS",
    "hybrid":           "HybridIDS",
    "hybrid_timing":    "HybridTimingIDS",
    "hybrid_frequency": "HybridFrequencyIDS",
    "hybrid_payload":   "HybridPayloadIDS",
    "payload_pct":      "PayloadPercentileIDS",
    "timing_ks":        "TimingKSIDS",
    "timing_gmm":       "TimingGMMIDS",
}

# ---------------------------------------------------------------------------
# Colour palettes
# ---------------------------------------------------------------------------
# v3 palette (4 baselines, colour-blind-safe — IBM Design Language)
BASELINE_COLORS_V3 = {
    "timing":   "#0072B2",   # blue
    "sequence": "#E69F00",   # orange
    "payload":  "#009E73",   # green
    "hybrid":   "#CC79A7",   # pink/magenta
}

# v4 palette (10 baselines, colorblind-safe — extended IBM Design Language +
# Paul Tol qualitative scheme).  Tested for protanopia, deuteranopia, and
# tritanopia using Coblis colour-blindness simulator.
BASELINE_COLORS = {
    "timing":           "#0072B2",   # blue (IBM)
    "sequence":         "#E69F00",   # orange (IBM)
    "payload":          "#009E73",   # green (IBM)
    "hybrid":           "#CC79A7",   # pink/magenta (IBM)
    "hybrid_timing":    "#56B4E9",   # sky blue (Tol)
    "hybrid_frequency": "#D55E00",   # vermillion (Tol)
    "hybrid_payload":   "#AA4499",   # purple (Tol)
    "payload_pct":      "#332288",   # indigo (Tol)
    "timing_ks":        "#44AA99",   # teal (Tol)
    "timing_gmm":       "#882255",   # wine (Tol)
}

# Line styles — secondary visual encoding for when colours are not sufficient
# (grayscale printing, dense overlays).  Original 4 = solid; hybrid ablations
# = dashed; timing/payload alternatives = dotted.
BASELINE_LINESTYLES = {
    "timing":           "-",
    "sequence":         "-",
    "payload":          "-",
    "hybrid":           "-",
    "hybrid_timing":    "--",
    "hybrid_frequency": "--",
    "hybrid_payload":   "--",
    "payload_pct":      ":",
    "timing_ks":        ":",
    "timing_gmm":       ":",
}

# Markers for degradation curves
BASELINE_MARKERS = {
    "timing":   "o",
    "sequence": "s",
    "payload":  "^",
    "hybrid":   "D",
    "hybrid_timing":    "v",
    "hybrid_frequency": "P",
    "hybrid_payload":   "X",
    "payload_pct":      "d",
    "timing_ks":        "h",
    "timing_gmm":       "H",
}

# Attack category colours (colorblind-safe — distinct hues, not shade variants)
CATEGORY_COLORS = {
    "unknown_id":           "#56B4E9",   # sky blue
    "known_id_fabrication": "#D55E00",   # vermillion
    "replay":               "#0072B2",   # blue
    "suspension":           "#009E73",   # green
    "correlated_signal":    "#E69F00",   # orange
    "uncategorized":        "#999999",   # gray
}

# Dataset visual properties (centralised; replaces ad-hoc definitions in
# gen_v4_paper_figures.py)
DS_COLORS = {"car_hacking": "#0072B2", "mirgu": "#E69F00", "road": "#009E73"}
DS_MARKERS = {"car_hacking": "o", "mirgu": "s", "road": "^"}

# ---------------------------------------------------------------------------
# Knob definitions
# ---------------------------------------------------------------------------
KNOB_NAMES = {
    1: "timing_jitter",
    2: "id_scheduling_permutation",
    3: "burst_ablation",
    4: "payload_degradation",
    5: "cross_signal_decorrelation",
}

KNOB_FULL_KEYS = {
    1: "knob_1_timing_jitter",
    2: "knob_2_id_scheduling_permutation",
    3: "knob_3_burst_ablation",
    4: "knob_4_payload_degradation",
    5: "knob_5_cross_signal_decorrelation",
}

KNOB_SHORT = {
    "knob_1_timing_jitter":               "K1:timing",
    "knob_2_id_scheduling_permutation":   "K2:sched",
    "knob_3_burst_ablation":              "K3:burst",
    "knob_4_payload_degradation":         "K4:payload",
    "knob_5_cross_signal_decorrelation":  "K5:cross",
}

KNOB_DISPLAY = {
    "1": "K1: Timing Jitter",
    "2": "K2: ID Scheduling",
    "3": "K3: Burst Ablation",
    "4": "K4: Payload Degrad.",
    "5": "K5: Cross-Signal Decorr.",
}

KNOB_DEFINITIONS = {
    1: {
        "name": "timing_jitter",
        "display": "Timing Jitter Injection",
        "description": (
            "Add Gaussian noise to per-ID IATs, destroying timing regularity."
        ),
        "hypothesis": (
            "TimingIDS and HybridIDS (which include timing features) should "
            "degrade; SequenceIDS and PayloadIDS should be unaffected."
        ),
        "modifies": ["timestamps"],
    },
    2: {
        "name": "id_scheduling_permutation",
        "display": "ID Scheduling Permutation",
        "description": (
            "Shuffle frame ordering within time windows, destroying ID "
            "transition structure."
        ),
        "hypothesis": (
            "SequenceIDS should degrade sharply (destroys bigram patterns); "
            "TimingIDS and PayloadIDS should be largely unaffected."
        ),
        "modifies": ["frame_order"],
    },
    3: {
        "name": "burst_ablation",
        "display": "Burst-Structure Ablation",
        "description": (
            "Spread intra-burst IATs toward non-burst regime, destroying "
            "bimodal timing."
        ),
        "hypothesis": (
            "TimingIDS and HybridIDS should degrade on datasets with bimodal "
            "timing (MIRGU/ROAD); not applicable to Car-Hacking."
        ),
        "modifies": ["timestamps"],
    },
    4: {
        "name": "payload_degradation",
        "display": "Payload Degradation",
        "description": "Replace payload bytes with uniform random values.",
        "hypothesis": (
            "PayloadIDS should degrade sharply (byte ranges destroyed); "
            "TimingIDS and SequenceIDS should be unaffected."
        ),
        "modifies": ["payloads"],
    },
    5: {
        "name": "cross_signal_decorrelation",
        "display": "Cross-Signal Decorrelation",
        "description": (
            "Destroy temporal payload correlations while preserving marginal "
            "distributions."
        ),
        "hypothesis": (
            "HybridIDS should degrade (temporal payload features disrupted); "
            "PayloadIDS should be unaffected (byte ranges preserved); "
            "TimingIDS/SequenceIDS should be unaffected."
        ),
        "modifies": ["payloads"],
    },
}

# ---------------------------------------------------------------------------
# Probe panels and their knob -> target maps (audit 2026-09-24, CP-08 / MG-06).
# The two panels are intentionally different estimands and are never merged:
#   ten_probe  : the manuscript DR (compute_v4_dr.py), target *lists* per knob
#   four_probe : the supplementary 4-probe DR (compute_4probe_dr.py), one target per knob
# Validation-metric targets (compute_knob_validation.KNOB_TARGET, metric dimensions) and the
# TSTR factor hypotheses are separate definitions and stay in their own modules.
# ---------------------------------------------------------------------------
PANELS = {
    "ten_probe": {
        "baselines": BASELINE_NAMES_V4,
        "targets": {
            "1": ["timing", "timing_ks", "timing_gmm"],
            "2": ["sequence"],
            "3": ["timing", "timing_ks", "timing_gmm"],
            "4": ["payload"],
            "5": None,
        },
    },
    "four_probe": {
        "baselines": BASELINE_NAMES_V3,
        "targets": {"1": "timing", "2": "sequence", "3": "timing", "4": "payload", "5": None},
    },
}

KNOB_APPLICABILITY = {
    1: ["car_hacking", "mirgu", "road"],
    2: ["car_hacking", "mirgu", "road"],
    3: ["mirgu", "road"],               # Car-Hacking has no burst structure
    4: ["car_hacking", "mirgu", "road"],
    5: ["car_hacking", "mirgu", "road"],
}

# ---------------------------------------------------------------------------
# Dataset metadata
# ---------------------------------------------------------------------------
DATASET_NAMES = {
    "car_hacking": "Car-Hacking",
    "mirgu":       "CAN-MIRGU",
    "road":        "ROAD",
}

DATASET_DIRS = {
    "car_hacking": OUTPUTS_ROOT / "car_hacking" / "step3",
    "mirgu":       OUTPUTS_ROOT / "mirgu" / "step3",
    "road":        OUTPUTS_ROOT / "road" / "step3",
}

DATASET_DIRS_V4 = {
    "car_hacking": OUTPUTS_ROOT / "car_hacking" / "step3_v4",
    "mirgu":       OUTPUTS_ROOT / "mirgu" / "step3_v4",
    "road":        OUTPUTS_ROOT / "road" / "step3_v4",
}

# ---------------------------------------------------------------------------
# Analysis thresholds
# ---------------------------------------------------------------------------
NEAR_RANDOM_THRESHOLD = 0.55
