"""Finite directed intervals in panel a and analytic loss functions in panel b."""
from pathlib import Path
from decimal import Decimal
import csv
import sys

from scipy.special import exp1

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "06_实验与结果" / "figures"))
from plot_depth import BLUE, RED, INK, GRID, MUTED, theme, label, np, plt


def curves(x):
    """x is tau/T. The piecewise law includes x=1 on the zero side."""
    x = np.asarray(x, dtype=float)
    above = x > 1
    y = np.log(2 * x[above] / (x[above] - 1))
    delta, slope = np.zeros_like(x), np.zeros_like(x)
    delta[above] = 2 * exp1(y)
    slope[above] = delta[above] + 1 / (x[above] * y)
    return delta, slope


def render():
    with (HERE / "weights.csv").open(encoding="ascii", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 39:
        raise ValueError("incomplete table")
    theme()
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.72, 2.68))
    fig.subplots_adjust(left=.097, right=.977, top=.83, bottom=.212, wspace=.38)
    label(a, "a", "Finite truncation error", -.195)
    label(b, "b", "Limiting loss of amplification", -.19)
    for ax in (a, b):
        ax.grid(axis="y", color=GRID, lw=.55)
    for frac, text, c, marker in [("0.875", "7/8", RED, "s"),
                                  ("0.75", "3/4", INK, "^"),
                                  ("0.5", "1/2", BLUE, "o")]:
        vals = [r for r in rows if r["B_over_pi"] == frac and int(r["R"]) >= 4]
        x = np.array([int(r["R"]) for r in vals])
        if not np.array_equal(x, 2 ** np.arange(2, 13)):
            raise ValueError("incorrect window lengths")
        intervals = [(Decimal(r["scaled_remainder_lo"]), Decimal(r["scaled_remainder_hi"]))
                     for r in vals]
        if not all(0 <= hi - lo <= Decimal("2e-27") for lo, hi in intervals):
            raise ValueError("invalid enclosures")
        h = np.cos(float(frac) * np.pi / 2)
        beta = (1 + 3*h*h)/(8*h) - (1+h*h)/4 - 1/12
        a.axhline(beta, color=c, lw=.8, ls=(0, (3, 2)), zorder=1)
        a.plot(x, [float((lo + hi)/2) for lo, hi in intervals], lw=1, marker=marker,
               ms=3.2, color=c, label=text)
    a.set_xscale("log", base=2)
    a.set_xticks([4, 16, 64, 256, 1024, 4096], ["4", "16", "64", "256", "1024", "4096"])
    a.set(xlim=(3, 5550), ylim=(-.084, .865), xlabel="Half-window  R", ylabel="Scaled remainder")
    a.legend(title=r"$B/\pi$", loc="upper right", ncols=3, borderaxespad=.2,
             handlelength=1.1, handletextpad=.3, columnspacing=.9)
    x = np.concatenate([np.linspace(0., 1., 51), 1+np.geomspace(1e-12, 3, 1200)])
    inc, weight = curves(x)
    if not np.all(weight >= inc) or np.any(weight[x <= 1]):
        raise ValueError("transition")
    b.axvline(1, color=MUTED, ls=(0, (3, 2)), lw=.9)
    b.plot(x, weight, color=RED, lw=1.55)
    b.plot(x, inc, color=BLUE, lw=1.5)
    b.text(2.28, .73, "Optimal weights", color=RED)
    b.text(2.2, .135, "Error increment", color=BLUE)
    b.text(.9, .69, "Threshold", ha="right", color=MUTED)
    b.set(xlabel=r"Relative noise budget  $\tau/T$", ylabel="Loss from log R + κ",
          xlim=(0, 4), ylim=(-.028, .84), xticks=range(5))
    folder = ROOT / "local/rehearsal/sampling"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(HERE / "threshold.png", dpi=325, facecolor="white")
    for ext in ("pdf", "svg"):
        fig.savefig(folder / ("threshold." + ext), facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    render()
