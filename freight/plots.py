"""Shared chart style: thin marks, recessive grid and axes, fixed equipment colours."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from freight import config  # noqa: E402


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": config.INK,
        "axes.edgecolor": config.AXIS,
        "axes.labelcolor": config.INK_SECONDARY,
        "axes.titlecolor": config.INK,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": config.GRID,
        "grid.linewidth": 0.8,
        "xtick.color": config.INK_SECONDARY,
        "ytick.color": config.INK_SECONDARY,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "lines.linewidth": 2,
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    })


def new_figure(nrows=1, ncols=1, width=10.0, height=4.6, **kwargs):
    apply_style()
    return plt.subplots(nrows, ncols, figsize=(width, height), **kwargs)


def subtitle(fig, text: str) -> None:
    """A one-line note under the figure, in secondary ink."""
    fig.text(0.01, -0.02, text, fontsize=8.8, color=config.INK_SECONDARY, ha="left", va="top")


def save(fig, name: str, out_dir: Path = config.FIGURES_DIR) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def dollars(ax, axis: str = "y") -> None:
    fmt = matplotlib.ticker.StrMethodFormatter("${x:,.0f}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def thousands(ax, axis: str = "y") -> None:
    fmt = matplotlib.ticker.StrMethodFormatter("{x:,.0f}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def log_axis(ax, axis: str, ticks, dollars: bool = False, decimals: int = 0) -> None:
    """Log scale with plain tick labels at chosen values (no 10^n notation)."""
    (ax.set_xscale if axis == "x" else ax.set_yscale)("log")
    target = ax.xaxis if axis == "x" else ax.yaxis
    target.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    target.set_minor_locator(matplotlib.ticker.NullLocator())
    prefix = "$" if dollars else ""
    target.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{prefix}{v:,.{decimals}f}" if decimals else f"{prefix}{v:,.0f}"))
