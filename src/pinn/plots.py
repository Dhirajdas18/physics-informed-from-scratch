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


def sweeps(sw: dict, fail: float, path: Path) -> None:
    """Relative L2 on the no-data stretch vs lam and vs physics-point count (mean, seed range)."""
    style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, (name, label) in zip(axes, (("lam", "λ (weight of the physics term)"),
                                        ("n_phys", "physics points on [0, 1]")), strict=True):
        v = [r["value"] for r in sw[name]]
        s = [r["summary"]["rel_l2"] for r in sw[name]]
        ax.fill_between(v, [x["min"] for x in s], [x["max"] for x in s], color=PINN, alpha=0.18,
                        lw=0)
        ax.plot(v, [x["mean"] for x in s], color=PINN, marker="o", ms=5)
        ax.axhline(fail, color=TEXT_2, ls=":", lw=1.2)
        ax.set(xscale="log", yscale="log", xlabel=label)
        ax.set_xticks(v, [f"{x:g}" for x in v])
        ax.minorticks_off()
    axes[0].set_ylabel("relative L2 after the last dot")
    axes[0].text(0.02, fail * 1.15, "fails above this line", color=TEXT_2, fontsize=9,
                 transform=axes[0].get_yaxis_transform())
    axes[0].set_title("Changing one setting at a time (5 seeds: line = mean, band = range)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def cases(panels: list, path: Path,
          title: str = "Physics-informed net (blue) vs true motion (grey), seed 0") -> None:
    """Seed-0 guess vs the true motion for each (w0, T) case, failing cases marked in the title."""
    style()
    n = len(panels)
    fig, axes = plt.subplots((n + 1) // 2, 2, figsize=(10, 2.3 * ((n + 1) // 2)), squeeze=False)
    for ax, (name, fails, t, x, t_data, pred) in zip(axes.flat, panels, strict=False):
        _shade_no_data(ax, float(t_data.max()), float(t.max()))
        ax.plot(t, x, color=TRUE, lw=4, solid_capstyle="round")
        ax.plot(t, np.clip(pred, -2, 2), color=PINN, lw=1.4)
        ax.set(xlim=(0, float(t.max())), ylim=(-1.15, 1.15))
        ax.set_title(f"{name}: {'fails' if fails else 'passes'}", fontsize=11)
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    fig.suptitle(title, x=0.01, ha="left",
                 fontweight="semibold", color=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


METHOD_STYLE = {"none": ("plain", MUTED), "fourier": ("Fourier features", SERIES[0]),
                "anneal": ("loss balancing (annealing)", SERIES[1]),
                "causal": ("causal training", SERIES[2])}


def fixes(cases_: list, methods, fail: float, path: Path) -> None:
    """Relative L2 per case and method: each seed a dot, the mean a short bar."""
    style()
    fig, ax = plt.subplots(figsize=(10, 4))
    k = len(methods)
    for ci, c in enumerate(cases_):
        for mi, m in enumerate(methods):
            label, colour = METHOD_STYLE[m]
            xpos = ci + (mi - (k - 1) / 2) * 0.18
            vals = [max(r["rel_l2"], 1e-4) for r in c["methods"][m]["seeds"]]
            ax.scatter([xpos] * len(vals), vals, s=14, color=colour, alpha=0.8, lw=0,
                       label=label if ci == 0 else None)
            mean = c["methods"][m]["summary"]["rel_l2"]["mean"]
            ax.plot([xpos - 0.07, xpos + 0.07], [mean, mean], color=colour, lw=2.4)
    ax.axhline(fail, color=TEXT_2, ls=":", lw=1.2)
    ax.text(len(cases_) - 0.5, fail * 1.15, "fails above this line", ha="right", color=TEXT_2,
            fontsize=9)
    ax.set_xticks(range(len(cases_)),
                  [f"ω0 = {c['w0']:g}, T = {c['T']:g}" for c in cases_])
    ax.set(yscale="log", ylabel="relative L2 after the last dot", xlim=(-0.5, len(cases_) - 0.5))
    ax.set_title("Each fix alone, same 20,000 steps (dots = 5 seeds, bar = mean)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncols=4)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def sigma_sweep(cases_: list, declared: float, fail: float, path: Path) -> None:
    """Fourier features: relative L2 vs the scale sigma, one line per case (mean of 5 seeds)."""
    style()
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ends = []
    for i, c in enumerate(cases_):
        sg = [r["sigma"] for r in c["sigma_sweep"]]
        v = [r["summary"]["rel_l2"]["mean"] for r in c["sigma_sweep"]]
        ax.plot(sg, v, color=SERIES[i], marker="o", ms=5)
        ends.append((v[-1], sg[-1], f"ω0 = {c['w0']:g}, T = {c['T']:g}"))
    # end labels at least 0.07 decades apart so close lines stay readable
    y_prev = -np.inf
    for v, x_end, label in sorted(ends):
        y = max(np.log10(v), y_prev + 0.07)
        ax.annotate(label, (x_end, v), xytext=(x_end * 1.12, 10 ** y), va="center",
                    color=TEXT_2, fontsize=9)
        y_prev = y
    ax.axhline(fail, color=TEXT_2, ls=":", lw=1.2)
    ax.axvline(declared, color=TEXT_2, lw=1, alpha=0.6)
    ax.set(xscale="log", yscale="log", xlabel="σ (scale of the Fourier frequencies)",
           ylabel="relative L2 after the last dot")
    sg = [r["sigma"] for r in cases_[0]["sigma_sweep"]]
    ax.set_xticks(sg, [f"{x:g}" for x in sg])
    ax.minorticks_off()
    ax.set_xlim(sg[0] * 0.8, sg[-1] * 3)
    ax.set_title(f"Fourier features: the scale σ (declared before any run: {declared:g})")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
