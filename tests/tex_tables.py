"""Re-export of the LaTeX-table readers (kept under src/verification so the verifier, the check tool
and the tests share one implementation)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from verification.tex_tables import strip_markup, tabular_rows, caption_of, footnote_of, compare_rows  # noqa: E402,F401
