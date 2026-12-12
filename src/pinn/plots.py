"""README charts in the shared series style: the spring with a net's guess, and loss curves."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e6e5e1"
# Categorical slots in fixed order (validated: CVD + normal-vision separation pass).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MUTED = "#a3a29c"


def style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_2,
            "axes.titlecolor": TEXT,
            "axes.titlesize": 13,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "lines.linewidth": 2,
            "legend.frameon": False,
            "legend.labelcolor": TEXT_2,
            "font.size": 10,
            "figure.dpi": 110,
        }
    )


ACCENT = SERIES[0]

TRUE = MUTED  # the true motion: a wide grey band under the nets' lines
DATA_ONLY = SERIES[1]
PINN = SERIES[0]


def _shade_no_data(ax, t_last: float, t_end: float) -> None:
    ax.axvspan(t_last, t_end, color=GRID, alpha=0.45, lw=0)
    ax.text((t_last + t_end) / 2, 0.04, "no data here", transform=ax.get_xaxis_transform(),
            ha="center", color=TEXT_2, fontsize=9)


def fit(t, x_true, t_data, x_data, nets: list[tuple[str, np.ndarray, str, str]], title: str,
        path: Path) -> None:
    """True motion, the measurements, and each net's guess (label, prediction, colour, dash)."""
    style()
    fig, ax = plt.subplots(figsize=(9, 3.8))
    _shade_no_data(ax, float(t_data.max()), float(t.max()))
    ax.plot(t, x_true, color=TRUE, lw=5, solid_capstyle="round", label="true motion")
    for label, pred, colour, dash in nets:
        ax.plot(t, pred, color=colour, ls=dash, label=label)
    ax.scatter(t_data, x_data, s=36, color=TEXT, zorder=5, edgecolor=SURFACE, linewidth=2,
               label=f"{len(t_data)} measurements")
    ax.set(xlabel="time t", ylabel="position x(t)", xlim=(0, float(t.max())))
    ax.set_title(title)
    ax.legend(loc="upper right", ncols=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def loss_curves(curves: list[list[tuple[int, float]]], colour: str, title: str,
                path: Path) -> None:
    """Training loss per step, one thin line per seed, log scale."""
    style()
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for curve in curves:
        steps, values = zip(*curve, strict=True)
        ax.plot(steps, values, color=colour, lw=1.2, alpha=0.85)
    ax.set(xlabel="training step", ylabel="data loss (MSE)", yscale="log")
    ax.set_title(title)
    ax.text(0.99, 0.95, f"{len(curves)} seeds", transform=ax.transAxes, ha="right", va="top",
            color=TEXT_2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def loss_terms(curve: list[tuple[int, float, float, float]], title: str, path: Path) -> None:
    """The data term and the weighted physics term of one run, log scale, named at line ends."""
    style()
    fig, ax = plt.subplots(figsize=(7, 3.4))
    steps = [c[0] for c in curve]
    for i, (label, colour) in enumerate((("data term", SERIES[2]),
                                         ("physics term (x λ)", SERIES[3])), start=2):
        values = [c[i] for c in curve]
        ax.plot(steps, values, color=colour, lw=1.6)
        ax.annotate(label, (steps[-1], values[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", color=TEXT_2)
    ax.set(xlabel="training step", ylabel="loss", yscale="log", xlim=(0, steps[-1] * 1.22))
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def residual(t, abs_r: dict[str, np.ndarray], t_phys, title: str, path: Path) -> None:
    """|x'' + 2d x' + w0^2 x| along t for the data-only and physics-informed nets."""
    style()
    fig, ax = plt.subplots(figsize=(9, 3.4))
    names = {"data": ("data-only net", DATA_ONLY, "--"),
             "pinn": ("physics-informed net", PINN, "-")}
    for key, r in abs_r.items():
        label, colour, dash = names[key]
        ax.plot(t, r, color=colour, ls=dash, label=label)
    ax.plot(t_phys, np.full(len(t_phys), 0.03), "|", color=TEXT, ms=9, clip_on=False,
            transform=ax.get_xaxis_transform(), label=f"{len(t_phys)} physics points")
    ax.set(xlabel="time t", ylabel="|residual|", yscale="log", xlim=(0, float(t.max())),
           ylim=(1e-2, 1e5))
    ax.set_title(title)
    ax.legend(loc="upper right", ncols=3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
