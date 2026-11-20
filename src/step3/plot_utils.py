"""
Step 3 — Shared Plotting Utilities
===================================

Reusable helpers for degradation curves, heatmaps, and figure saving.

Consumed by: plots.py, gen_v4_comparison_plots.py, analysis.py
"""

import numpy as np
import matplotlib.pyplot as plt

from core.paths import guard_write  # audit 2026-09-24, Phase 1.3: refuse writes into the frozen archive


# ---------------------------------------------------------------------------
# Heatmap annotation  (used in ≥4 places)
# ---------------------------------------------------------------------------
def annotate_heatmap(ax, matrix, fmt=".3f", threshold=0.1,
                     fontsize=9, fontweight="bold"):
    """Add numeric labels to each cell of an imshow heatmap.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    matrix : np.ndarray  (rows × cols)
    fmt : str            format spec for the value
    threshold : float    cells with |value| > threshold get white text
    fontsize : int
    fontweight : str
    """
    nrows, ncols = matrix.shape
    for i in range(nrows):
        for j in range(ncols):
            val = matrix[i, j]
            color = "white" if abs(val) > threshold else "black"
            ax.text(j, i, f"{val:{fmt}}", ha="center", va="center",
                    fontsize=fontsize, fontweight=fontweight, color=color)


# ---------------------------------------------------------------------------
# Standard degradation-curve axis configuration
# ---------------------------------------------------------------------------
def setup_degradation_ax(ax, title=None, xlabel="Degradation Level",
                         ylabel="ROC-AUC", ylim=(0.3, 1.05), grid_alpha=0.3,
                         chance_line=True):
    """Apply standard cosmetics to a degradation-curve axis.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    title : str or None
    xlabel, ylabel : str
    ylim : tuple
    grid_alpha : float
    chance_line : bool   if True, draw a dotted line at AUC=0.5
    """
    if title:
        ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_ylim(ylim)
    ax.grid(True, alpha=grid_alpha)
    if chance_line:
        ax.axhline(y=0.5, color="gray", linestyle=":", alpha=0.5)


# ---------------------------------------------------------------------------
# Save + close + print
# ---------------------------------------------------------------------------
def save_figure(fig, path, dpi=300, tight_rect=None):
    """Save a figure, close it, and print the filename.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    path : Path or str
    dpi : int
    tight_rect : tuple or None   passed to tight_layout(rect=...)
    """
    if tight_rect:
        fig.tight_layout(rect=tight_rect)
    else:
        fig.tight_layout()
    guard_write(path)  # raises FrozenArchiveError on an archived destination
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    fname = getattr(path, "name", str(path).rsplit("/", 1)[-1])
    print(f"  Saved {fname}")
