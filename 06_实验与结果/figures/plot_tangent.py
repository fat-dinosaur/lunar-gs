"""One-step signed height example recorded from the reference CUDA backend.

Use all 96 outcomes in each condition. The reader is shown both the objective
and its failure to track the surface. This is a designed scene, not a survey.
"""
import csv
from hashlib import sha256
import json

from plot_depth import ROOT, BLUE, RED, INK, MUTED, GRID, np, plt, theme, save

SOURCE = ROOT / "05_算法代码/official_tangent"


def load_table(name):
    path = SOURCE / (name + ".csv")
    meta = json.loads((SOURCE/"summary.json").read_text(encoding="utf8"))
    if sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != meta["tables"][path.name]:
        raise ValueError(path.name)
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def ratios(rows, case):
    block = [r for r in rows if r["case"] == case]
    if len(block) != 96 or len({(r["j"], r["tau"]) for r in block}) != 96:
        raise ValueError("denominator")
    mask = np.array([not r["failures"] for r in block])
    return mask, np.array([[float(r[k+"1"])/float(r[k+"0"]) for r in block]
                          for k in ("L", "E", "Q")])


def panel(ax, mark, title):
    ax.text(-.08, 1.16, mark, fontsize=10, weight="bold", transform=ax.transAxes)
    ax.text(.022, 1.16, title, fontsize=8, weight="bold", transform=ax.transAxes)


def draw():
    views, rows = load_table("views"), load_table("pairs")
    theme()
    fig = plt.figure(figsize=(183/25.4, 113/25.4))
    grid = fig.add_gridspec(2, 2, width_ratios=(1, 1.15), height_ratios=(1, 1.08))
    fig.subplots_adjust(left=.113, right=.971, top=.915, bottom=.11, hspace=.82, wspace=.48)
    a, b, c, d = [fig.add_subplot(x) for x in grid]
    panel(a, "a", "Two cameras, same surface")
    panel(b, "b", "One step from matched brightness")
    panel(c, "c", "Model loss across all 96 trials")
    panel(d, "d", "Height error for the same trials")
    palette = (BLUE, RED)
    a.axvline(0, lw=.6, c=MUTED, ls=(0,(3,2)), zorder=0)
    for i, (s, y) in enumerate(((.75, 1), (-.9, 0))):
        v = [r for r in views if float(r["s"]) == s and r["case"] == "main"]
        if len(v) != 24:
            raise ValueError("views")
        for k, field in enumerate(("dP", "J")):
            t = np.array([float(r[field])*1000 for r in v])
            if (k == 0 and t.max() >= 0) or (k == 1 and t.min() <= 0):
                raise ValueError(field)
            a.hlines(y, t.min(), t.max(), colors=palette[k], lw=2.4)
            a.scatter(np.median(t), y, color=palette[k], marker=["o","s"][k], s=19, zorder=3)
            a.text(np.median(t), y+.18, f"{np.median(t):+.2f}", color=palette[k],
                   fontsize=7, ha="center", bbox=dict(fc="white", ec="none", pad=.5))
    a.set(yticks=[1, 0], yticklabels=["s = +0.75", "s = −0.90"], xlim=(-11, 68),
          ylim=(-.5, 1.78), xticks=[0, 20, 40, 60], xlabel=r"Brightness derivative  ($\times\,10^{-3}$)")
    a.text(-1.5, 1.54, "Sensor", color=BLUE, ha="center", fontsize=7,
           bbox=dict(fc="white", ec="none", pad=.5))
    a.text(53, 1.54, "Splat", color=RED, ha="center", fontsize=7)
    accepted, vals = ratios(rows, "main")
    if sum(accepted) != 94:
        raise ValueError("primary count")
    x = 100*vals[0]
    y = 100*(vals[1]-1)
    b.scatter(x[accepted], y[accepted], c=RED, s=8, alpha=.6, lw=0)
    b.scatter(x[~accepted], y[~accepted], marker="x", c=INK, s=20, lw=1)
    b.set(xlabel="Model loss retained  (%)", ylabel="Height error increase  (%)",
          xlim=(0,3.6), ylim=(2.75,2.93), yticks=[2.76,2.8,2.84,2.88,2.92])
    b.text(.04,.91,"94 pass     × 2 branch changes",transform=b.transAxes,fontsize=7)
    b.grid(color=GRID, lw=.45)
    conditions = ["main", "narrow", "normalized", "x", "aa"]
    labels = ["Full pixel", "Half width", "Normalized", "Control", "AA on"]
    for ax, k in ((c, 0), (d, 1)):
        if k:
            ax.axvspan(0, 1, color="#EDF6F8", zorder=0)
        ax.axvline(1, color=MUTED, lw=.8, ls=(0,(3,2)), zorder=1)
        for j, case in enumerate(conditions):
            ok, vals = ratios(rows, case)
            if sum(ok) != (0 if case == "aa" else 94):
                raise ValueError("control count")
            arr = vals[k]
            y0 = 4-j
            color = MUTED if case == "aa" else BLUE if np.median(arr)<1 else RED
            dy = .14*np.sin(np.arange(96)*2.39996)
            ax.scatter(arr[ok], y0+dy[ok], s=6, lw=0, color=color, alpha=.26)
            ax.scatter(arr[~ok], y0+dy[~ok], s=8, lw=.55, color=INK, marker="x")
            med = np.median(arr)
            ax.scatter(med, y0, marker="D", s=13, lw=.45, edgecolor="white", color=color)
            if k:
                ax.text(med+(.067 if med<1 else -.064), y0,
                        f"{100*(med-1):+.2f}%", color=color,
                        ha="left" if med<1 else "right", va="center", fontsize=7.1)
        ax.set(yticks=range(4,-1,-1), yticklabels=labels, ylim=(-.6,4.6))
        ax.grid(axis="y",color=GRID,lw=.45)
    c.set_xscale("log")
    c.set(xlim=(6.e-8,1.e2), xticks=[1e-7,1e-5,1e-3,1e-1,1e1],
          xlabel="Loss after / before")
    d.set(xlim=(0,1.12), xticks=[0,.25,.5,.75,1], xlabel="Absolute height error after / before")
    save(fig, "tangent", "E012")


if __name__ == "__main__":
    draw()
