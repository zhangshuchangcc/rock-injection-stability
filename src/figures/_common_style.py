"""Shared Matplotlib configuration and colors for the manuscript figures."""
import os
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
THEORY_SRC_DIR = PROJECT_ROOT / "src" / "theory"
if str(THEORY_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(THEORY_SRC_DIR))

RESULTS_DIR = Path(os.environ.get("ROCK_RESULTS_DIR", str(PROJECT_ROOT / "results")))
FIGURES_DIR = Path(os.environ.get("ROCK_FIGURE_DIR", str(PROJECT_ROOT / "figures")))

TEAL = "#0F766E"
TEAL_LIGHT = "#CCFBF1"
BLUE = "#1D4ED8"
BLUE_LIGHT = "#DBEAFE"
AMBER = "#B45309"
AMBER_LIGHT = "#FEF3C7"
CRIMSON = "#991B1B"
CRIMSON_LIGHT = "#FEE2E2"
INK = "#0F172A"
DARK_GRAY = "#334155"
MID_GRAY = "#64748B"
LIGHT_GRAY = "#94A3B8"
PALE_GRAY = "#CBD5E1"
BG_GRAY = "#F1F5F9"


def figure_size_mm(width, height):
    return width / 25.4, height / 25.4


def add_panel_tag(ax, label):
    ax.annotate(
        label,
        (0, 1),
        xycoords="axes fraction",
        xytext=(-17, 7),
        textcoords="offset points",
        weight="bold",
        size=8.8,
        va="bottom",
        annotation_clip=False,
    )


def bar_colors(n_bars, primary_idx, secondary_idx, primary_color, base_color, secondary_color):
    colors = [base_color] * n_bars
    colors[secondary_idx] = secondary_color
    colors[primary_idx] = primary_color
    return colors


def apply_plot_style():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7.6,
        "axes.titlesize": 8.0,
        "axes.labelsize": 7.8,
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.3,
        "legend.fontsize": 7.3,
        "legend.frameon": False,
        "mathtext.fontset": "stix",
        "axes.grid": False,
        "lines.linewidth": 1.35,
        "lines.markersize": 4.2,
        "savefig.dpi": 600,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def save_figure(fig, stem):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIGURES_DIR / f"{stem}.pdf"
    png_path = FIGURES_DIR / f"{stem}.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=600)
    plt.close(fig)
    return pdf_path, png_path
