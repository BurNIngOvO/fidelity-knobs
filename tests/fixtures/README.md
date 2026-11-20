# Test fixtures (pinned references)

- `paper_figures_provenance_2026-09-18.json` — provenance file of the verified figure redraw
  (`reviewmodification/overleaf_2026-09-18/figures_regenerated/provenance.json`): input hashes and
  every plotted value of the five manuscript figures. `src/step3/paper_figures_2026_09.py` must
  reproduce its `plotted` block exactly.
- `overleaf_2026-09-23_tables/*.tex` — the three `\input`ed tables of the Overleaf snapshot of
  2026-09-23 (`main.tex` sha256 d2abed5c...; full hashes in `SHA256SUMS.txt`). Words changed since
  the submitted version are wrapped in `\CumAdded{...}`; the comparison strips that markup. The
  generators must reproduce every cell.

Copied 2026-09-24 (change plan Phase 3.2). Reference copies; never edited here.
