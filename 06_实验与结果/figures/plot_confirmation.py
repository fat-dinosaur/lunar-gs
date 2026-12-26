"""E006. Why better average grid fidelity can coexist with worse pit depth."""
from pathlib import Path
import sys

import numpy as np

from plot_depth import BLUE, RED, INK, GRID, MUTED, ROOT, plt, theme, save

sys.path.insert(0, str(ROOT/"06_实验与结果/replication/E006"))
from decompose import BASES, tabulate
from lunargs.records import read_json, RECORDS

PAIR = "#36568E"
BG = "#339388"


def top(ax, letter, title):
    ax.text(-.19, 1.13, letter, fontsize=10, fontweight="bold", transform=ax.transAxes)
    ax.text(0., 1.13, title, fontsize=8., fontweight="bold", transform=ax.transAxes)


def make():
    theme()
    report, blocks, strata = tabulate()
    full = read_json(RECORDS/"E006/summary.json")
    paired = [b for b in blocks if b["baseline"] == "robust"]
    cells = [s for s in strata if s["baseline"] == "robust"]
    fig = plt.figure(figsize=(183/25.4, 128/25.4))
    a, b, c, d = fig.subplots(2, 2).flat
    fig.subplots_adjust(left=.111, right=.975, top=.897, bottom=.145, hspace=.66, wspace=.43)
    top(a, "a", "Registered joint criterion")
    names = ("Robust", "Initial", "Anchor", "1st order")
    val = [full["comparisons"][k]["wins"] for k in BASES]
    pos = np.arange(4)
    a.barh(pos, val, height=.52, color=BLUE)
    a.axvline(64, color=INK, lw=.75, dashes=(3, 2))
    for i, y in enumerate(val):
        a.text(y+2, i, f"{y}/128", va="center", fontsize=7.,
               bbox=dict(boxstyle="square,pad=.09", facecolor="white", edgecolor="none"))
    a.set(xlim=(0, 128), ylim=(3.65, -.65), xlabel="Successful terrain blocks",
          yticks=pos, yticklabels=names, xticks=[0, 32, 64, 96, 128])
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    a.grid(axis="x", color=GRID, lw=.45)

    top(b, "b", "Pit depth vs grid error")
    x = np.array([r["grid_mean"] for r in paired])*100
    y = np.array([r["abs_P"] for r in paired])*100
    b.axhline(0, lw=.6, color=INK)
    b.grid(color=GRID, lw=.45)
    for mask, color, marker in [(y > 0, RED, "o"), (y <= 0, BLUE, "^")]:
        b.scatter(x[mask], y[mask], s=12, marker=marker, c=color,
                  edgecolor="white", linewidths=.24, alpha=.82)
    b.text(.04,.87, f"{sum(y > 0)} larger errors", color=RED, transform=b.transAxes, fontsize=7.)
    b.text(.96,.06, f"{sum(y <= 0)} smaller", color=BLUE, ha="right", transform=b.transAxes, fontsize=7.)
    b.set(xlim=(-24, -10), ylim=(-45, 52), xticks=[-24, -20, -16, -12],
          yticks=[-40, -20, 0, 20, 40], xlabel="Change in mean grid MAE (cm)",
          ylabel="Change in pit-depth MAE (cm)")
    top(c, "c", "Decomposition of total error")
    top(d, "d", "Change in pit–mimic contrast error")
    t = np.arange(len(cells))
    for ax in (c, d):
        ax.axhline(0, color=INK, linewidth=.7)
        ax.axvline(3.5, ymax=.82 if ax is c else 1., color=MUTED, lw=.6, ls="--")
        ax.grid(color=GRID, linewidth=.4, axis="y")
        ax.set(xlim=(-.7,7.7), xticks=t,
               xticklabels=["8 F","8 C","12 F","12 C"]*2, ylabel="Change in error (cm)")
        for center, angle in ((.25, 4), (.75, 16)):
            ax.text(center, -.25, f"±{angle}°", ha="center", transform=ax.transAxes, fontweight="bold")
        ax.tick_params(axis="x", labelsize=6.7, length=2)
    for name, delta, color, label in [("PM_envelope", -.16, PAIR, "Pit + mimic"),
                                       ("F_extension", .16, BG, "Extra from background")]:
        c.bar(t+delta, [r[name]*100 for r in cells], width=.31, color=color, label=label)
    c.set_ylim(-15, 10.5)
    c.set_yticks([-15, -10, -5, 0, 5])
    c.legend(ncol=2, loc="upper center", borderpad=.3, columnspacing=1.3,
             handletextpad=.5, handlelength=1., fontsize=6.6)
    change = np.array([r["PM"] for r in cells])*100
    d.set_ylim(-13, 11)
    d.set_yticks([-10, -5, 0, 5, 10])
    for j, value in enumerate(change):
        color = BLUE if value < 0 else RED
        d.plot([j,j], [0,value], color=color, lw=1.4)
        d.plot(j, value, marker="o" if value > 0 else "^", color=color, markersize=4.2)
    d.text(.06,.86,"Lower in 4/4", transform=d.transAxes, color=BLUE)
    d.text(.94,.08,"Higher in 4/4", ha="right", transform=d.transAxes, color=RED)
    fig.text(.54, .023, "Pit diameter (m) and illumination    F  fixed     C  changed",
             fontsize=7, ha="center")
    assert all(x < 0) and len(y) == report["robust"]["complete"]
    assert np.all(change[:4] < 0) and np.all(change[4:] > 0)
    save(fig, "confirmation", "E006")


if __name__ == "__main__":
    make()
