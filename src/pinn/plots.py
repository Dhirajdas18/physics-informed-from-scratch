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


INVERSE_STYLE = {"pinn": ("physics-informed net", SERIES[0]),
                 "closed_form": ("closed-form fit", SERIES[1]),
                 "ode": ("ODE-solver fit", SERIES[2])}
SPAN_NAME = {"post": "first 36%", "full": "[0, 1]"}


def inverse_success(cells: list, noises, layouts, methods, path: Path) -> None:
    """Share of runs (5 seeds x 5 starts) within 5% on both constants, one panel per noise."""
    style()
    fig, axes = plt.subplots(1, len(noises), figsize=(11, 3.8), sharey=True)
    k, width = len(methods), 0.8 / len(methods)
    for ax, noise in zip(axes, noises, strict=True):
        for j, m in enumerate(methods):
            vals = [next(c for c in cells if (c["n_data"], c["span"], c["noise"]) == (n, s, noise))
                    ["methods"][m]["summary"]["success_share"] for n, s in layouts]
            x = np.arange(len(layouts)) + (j - (k - 1) / 2) * width
            ax.bar(x, vals, width * 0.9, color=INVERSE_STYLE[m][1], label=INVERSE_STYLE[m][0])
        ax.set_xticks(range(len(layouts)), [f"{n} on\n{SPAN_NAME[s]}" for n, s in layouts],
                      fontsize=8.5)
        ax.set_title(f"noise σ = {noise:g}", fontsize=11)
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("share of runs within 5%")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=k, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path)
    plt.close(fig)


def inverse_paths(paths: list, d: float, w0: float, path: Path) -> None:
    """Seed 0: the learned d and w0 over training from each of the 5 starts."""
    style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for i, p in enumerate(paths):
        label = f"start ({p['start'][0]:g}, {p['start'][1]:g})"
        axes[0].plot(p["steps"], p["d"], color=SERIES[i], lw=1.6, label=label)
        axes[1].plot(p["steps"], p["w0"], color=SERIES[i], lw=1.6)
    ticks = {"d": [1, 2, 5, 10, 20, 50], "ω0": [8, 10, 15, 20, 30]}
    for ax, truth, name in ((axes[0], d, "d"), (axes[1], w0, "ω0")):
        ax.axhline(truth, color=TEXT_2, ls=":", lw=1.2)
        ax.set(xlabel="training step", ylabel=f"learned {name}", yscale="log")
        ax.set_yticks(ticks[name], [f"{v:g}" for v in ticks[name]])
        ax.minorticks_off()
        ax.set_xticks(range(0, 20001, 5000), [f"{v:,}" for v in range(0, 20001, 5000)])
        ax.set_title(f"{name} (true {truth:g}, dotted)", fontsize=11)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def burgers_snapshots(x, t, ref, others: dict, at, path: Path) -> None:
    """u(x) at a few times: exact (grey band) and each method's line."""
    style()
    fig, axes = plt.subplots(1, len(at), figsize=(11, 3.4), sharey=True)
    styles = [(SERIES[0], "-"), (SERIES[1], (0, (5, 4)))]
    for ax, ti in zip(axes, at, strict=True):
        j = int(np.argmin(np.abs(t - ti)))
        ax.plot(x, ref[:, j], color=TRUE, lw=5, solid_capstyle="round", label="exact")
        for (name, u), (c, ls) in zip(others.items(), styles, strict=False):
            ax.plot(x, u[:, j], color=c, lw=1.5, ls=ls, label=name)
        ax.set(title=f"t = {t[j]:.2f}", xlabel="x", xlim=(-1, 1))
    axes[0].set_ylabel("u")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(path)
    plt.close(fig)


def burgers_cost(fd: list, nets: dict, path: Path) -> None:
    """Error against wall time: the finite-difference grids as a line, each trained net as a dot."""
    style()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot([r["seconds"] for r in fd], [r["rel_l2"] for r in fd], color=SERIES[1], marker="o",
            ms=5, lw=1.5, label="finite differences (cells labelled)")
    for r in fd:
        ax.annotate(f"{r['cells']:,}", (r["seconds"], r["rel_l2"]), xytext=(5, 3),
                    textcoords="offset points", fontsize=8, color=TEXT_2)
    names = {"lbfgs": ("PINN, Raissi's setup (L-BFGS)", SERIES[0]),
             "adam": ("PINN, spring defaults (Adam)", SERIES[2])}
    for m, v in nets.items():
        ax.scatter([r["seconds"] for r in v["runs"]], [r["rel_l2"] for r in v["runs"]],
                   color=names[m][1], s=36, label=names[m][0], zorder=3)
    ax.set(xscale="log", yscale="log", xlabel="wall time (s, this laptop's CPU)",
           ylabel="relative L2 error vs exact")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("Burgers: error against time (5 seeds per net)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


SUMMARY_METHODS = {"pinn": ("PINN, as the post", 0), "best_fix": ("PINN, best published fix", 2),
                   "ode_fit": ("ODE fit, d and ω0 unknown", 1),
                   "ode_known": ("ODE solver, d and ω0 known", 3)}


def summary(rows: list, cases, fail: float, path: Path) -> None:
    """Error after the last measurement per spring case and method (log), failure line dashed."""
    style()
    fig, ax = plt.subplots(figsize=(8, 4))
    labels = [f"ω0 = {w0:g}, T = {T:g}" for w0, T in cases]
    floor = 1e-12  # the exact solver's error is at rounding level: drawn at the floor
    for k, (m, (name, c)) in enumerate(SUMMARY_METHODS.items()):
        ys = [max(r["rel_l2"], floor) for w0, T in cases for r in rows
              if r["method"] == m and (r["w0"], r["T"]) == (w0, T)]
        ax.scatter(np.arange(len(cases)) + (k - 1.5) * 0.15, ys, color=SERIES[c], s=40,
                   label=name, zorder=3)
    ax.axhline(fail, color=MUTED, ls="--", lw=1)
    ax.text(0.99, fail * 1.4, f"fails above {fail}", transform=ax.get_yaxis_transform(),
            ha="right", fontsize=8, color=TEXT_2)
    ax.set(yscale="log", xticks=range(len(cases)), xticklabels=labels,
           ylabel="relative L2 after the last dot")
    ax.legend(frameon=False, fontsize=9, loc="center right")
    ax.set_title("The spring cases: four ways to predict past the 10 dots")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
