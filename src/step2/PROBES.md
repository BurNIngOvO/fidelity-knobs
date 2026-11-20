# Step 2 probes (ten primary IDS baselines + two deep probes)

Reference for what each probe scores, which frames it cannot score, and where its randomness
comes from. Written from the class bodies in `main.py`, `lstm_ids.py` and `transformer_ids.py`
(audit 2026-09-24, Phase 3.4). Class docstrings are summaries; this file states the policies that
matter for interpreting the AUC grids.

## Naming

| key (`BASELINE_NAMES_V4`) | class | manuscript / table name |
|---|---|---|
| `timing` | `TimingIDS` | TimingIDS (Tim) |
| `sequence` | `SequenceIDS` | SequenceIDS (Seq) |
| `payload` | `PayloadIDS` | PayloadIDS (Pay) |
| `hybrid` | `HybridIDS` | HybridIDS (Hyb) |
| `hybrid_timing` | `HybridTimingIDS` | HybridTimingIDS (H-Tim) |
| `hybrid_frequency` | `HybridFrequencyIDS` | HybridFreqIDS (H-Freq) |
| `hybrid_payload` | `HybridPayloadIDS` | HybridPayloadIDS (H-Pay) |
| `payload_pct` | `PayloadPercentileIDS` | PayloadPctIDS (Pay-Pct) |
| `timing_ks` | `TimingKSIDS` | TimingKSIDS (T-KS) |
| `timing_gmm` | `TimingGMMIDS` | TimingGMMIDS (T-GMM) |

The first four are the v3 panel (`BASELINE_NAMES_V3`); the ten together are the v4 panel. Ten-probe
knob targets (`constants.PANELS["ten_probe"]`): K1 and K3 -> {timing, timing_ks, timing_gmm};
K2 -> {sequence}; K4 -> {payload}; K5 -> none. The four-probe map has single targets and stays a
separate panel.

## What each probe scores

**TimingIDS** -- per-ID Gaussian z-score of the frame's inter-arrival time (IAT). Fit: per ID with at
least 10 frames, IAT mean/std after dropping IATs above 10 x the ID's median (recording-gap clipping,
kept only when more than five IATs remain). Score: |IAT - mean| / std for every frame whose ID has
statistics; the first frame of each ID and **frames of IDs unseen in training score 0.0**.

**TimingKSIDS** -- per-ID two-sample Kolmogorov-Smirnov D statistic between the IATs of centred windows
(up to 100 IATs, stride 50 plus the final position, linear interpolation between anchors) and the
ID's training IATs. No p-value is computed. The centred windows include future IATs, so this is offline
scoring. Fit: gap-clipped training IATs, subsampled to at most 500 per ID with
`np.random.RandomState(42)` (a fixed model seed, see Randomness). IDs with fewer than 20 training
frames are skipped and score 0. Windows containing fewer than five IATs produce zero anchor scores.

**TimingGMMIDS** -- per-ID Gaussian mixture fitted offline on IATs, score = negative log-density. Fit: IDs with at
least 30 frames and 30 IATs, gap-clipped; `n_components = min(3, n_iats // 10)`, `covariance_type="full"`,
`max_iter=100`, `random_state=42`. **Fallback:** if `GaussianMixture.fit` raises, the ID gets a (mean, std)
z-score model instead; since 2026-09-24 the fit counts these (`fit_diagnostics()` ->
`n_fitted_gmm`, `n_fallback`, `fallback_ids`, `n_skipped_short`) and warns once per fit when any
fallback occurred. Unseen IDs score 0.

**SequenceIDS** -- ID-bigram transition score `-log(P(next | prev) + 1e-6)` from the benign transition
matrix; **unseen transitions and unseen IDs receive the floor score = 1.5 x the largest training
transition score** when that maximum is positive (or 20.0 when no transition exists). If all
observed transitions are deterministic and their scores are nonpositive, the current floor is
strictly greater than their maximum (zero for default smoothing); this fixes the historical
negative-floor rank reversal without changing nondegenerate scores. The lookup table is indexed over the distinct
IDs seen in training (compact index, at most 20,000 distinct IDs), so 29-bit identifiers work.

**PayloadIDS** -- per-ID, per-byte range [min, max] from training; score = total out-of-range distance
over the eight stored bytes. **Frames of IDs unseen in training receive the maximum possible score
255 x 8 = 2040 by design** (novelty-detection policy, CORE-13): on Car-Hacking DoS/fuzzing files the
score is driven by the unseen ID, not by byte values, which is why the manuscript groups K4 results by
attack file. Zero padding of short payloads is scored as data.

**PayloadPercentileIDS** -- as PayloadIDS with [p2, p98] bounds for IDs with at least 50 training
frames; IDs with fewer training frames use their observed [min, max] bounds. Only IDs absent from
training receive the maximum score 2040.

**HybridIDS** -- Isolation Forest (100 trees, contamination 0.01) on 22 window features computed on
windows of `WINDOW_SIZE` frames with 50 % overlap: timing [0:4] = mean/std/min/max adjacent bus-level
IAT; ID-count [4:6] = number of distinct IDs, share of the most frequent ID; payload [6:22] = per-byte
mean and std pooled across IDs. ID-count features are counts and proportions, not rates per unit
time. Frame score = the largest window score covering the frame. `random_state` is the run seed
for all four primary probes in the HybridIDS family.

**HybridTimingIDS / HybridFrequencyIDS / HybridPayloadIDS** -- feature-group variants using columns
[0:4], [4:6], [6:22], respectively. Each fits a separate Isolation Forest with the same windowing
and model configuration as HybridIDS. Comparing their responses with the full-model response
provides feature-subset diagnostics (manuscript "feature masking"); it does not isolate independent
causal contributions of feature groups.

**Deep probes (supplement)** -- `LSTMIDS` (LSTM autoencoder, window 32, hidden 64, 30 epochs) and the
next-frame `TransformerIDS`. Training windows: `sampling="windows"` (default, contiguous windows of the
full stream, random subset of 12,500) or the legacy `"frames"` mode that reproduces the pre-2026-09-02
runs. Score = per-frame reconstruction (or prediction) error, **z-normalised by the training error and
clipped to [0, 1]**; frames beyond mean + 3 SD tie at 1.0, so this is not the raw-error AUC (CORE-09;
`score(..., return_raw=True)` returns the unclipped error). GPU runs are bitwise reproducible only with
`deterministic=True` (CORE-10; not set for the archived grids).

`LSTMIDS.score` raises if unfitted or if no complete scoring window exists, with the same
failure policy for `return_raw=False` and `True`; it never returns a successful all-zero array
for those cases. An unsuccessful refit invalidates the earlier fitted model. Supported,
successfully fitted scoring retains the existing clipped/raw score definitions.

## Input and non-finite score policy (2026-10-31)

The shared loader validates finite, nondecreasing timestamp seconds and aligned ID/DLC/payload/
label rows before splitting. Zero intervals remain valid. Primary benign inputs must carry
only label 0; invalid inputs raise instead of being silently sorted or relabelled.

`evaluate_scores` rejects NaN and infinite scores by default. Explicit
`nonfinite_policy="legacy"` reproduces the archived mapping (NaN/-inf to zero, +inf to twice
the largest finite score), warns and records `n_nonfinite_scores`. This compatibility mapping
can alter ranking and must be named when replaying a historical protocol. Finite-score AUC
and other metric calculations retain their existing values.

## Randomness: what the seed controls

| source | controlled by | note |
|---|---|---|
| knob operators (K1, K2, K4, K5) | run seed via `step3.rng` key `(seed, knob, level)` | rule `current` = round(level*10000); `legacy` = int(level*100) for archived rows (profile `reconstruction`) |
| K3 | none | deterministic operator |
| HybridIDS family | run seed (`random_state=seed`) | Isolation Forest subsampling |
| TimingGMMIDS | fixed `random_state=42` | model seed, independent of the run seed |
| TimingKSIDS training subsample | fixed `RandomState(42)` | model seed, independent of the run seed |
| TimingIDS, SequenceIDS, PayloadIDS, PayloadPctIDS | none | deterministic given the data |
| Step-2/3 train-test split | none | chronological split; the `seed` argument of `build_train_test_split` is unused |
| deep probes | run seed (`torch.manual_seed`, `np.random.seed`) | GPU kernels nondeterministic unless `deterministic=True` |

Repeating a deterministic probe across seeds therefore measures operator randomness only
(CORE-06); identical values across seeds for K3 x {TimingIDS, ...} are expected, and the
significance code treats such constant contrasts by an explicit policy (`CONTRAST_POLICIES`).

## Recording-gap policy (CORE-05)

* **Step 2** (`run_step2`): detected recording gaps in the benign stream are recorded
  (`_metadata.timing_gap_clipping`) and a `timing_gap_mask` removes training frames inside those gaps
  for the timing-family and hybrid baselines; `_metadata.gap_policy` names this.
* **Step 3** (`run_step3`): the gap-exclusion mask is intentionally **not** applied; probes train on the
  raw chronological 80/20 split so that the knob operators see the unmodified stream. The run manifest
  and `_metadata` record `gap_policy = "none"`. The per-ID gap clipping inside TimingIDS / TimingKSIDS /
  TimingGMMIDS (IATs above 10 x median dropped) applies in both steps.

The two steps therefore differ by design; AUC0 values of the timing probes can differ slightly between
the Step-2 table and the Step-3 level-0 curves, which is why the manuscript's AUC0 table and the
near-random map use the Step-3 scope.

## Eligibility

A probe is near-random on a dataset when its Step-3 level-0 AUC, averaged over knobs, is below
`NEAR_RANDOM_THRESHOLD = 0.55`; such probes are excluded from DR and marked with a dagger in the
tables. Their delta values are reported but uninformative.

## DLC and payload padding (A-10)

The DLC column is parsed and carried through Steps 2 and 3 for provenance only: no probe consumes it (`holdout_dlcs` in `step3/main.py` is unused by design), K2 moves it together with the frame's ID and payload, and payloads shorter than eight bytes are zero-padded, so the payload probes score the padding as data. Variable-DLC datasets therefore act on the payload probes through the padding, not through DLC.
