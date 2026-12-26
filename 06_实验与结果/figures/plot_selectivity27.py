"""E027. Gains and lost amplitude on fixed denominators. No conditional success rates."""
from pathlib import Path
import csv
import json
from matplotlib.patches import Patch
from plot_depth import BLUE, RED, GRID, INK, MUTED, theme, label, np, plt, ROOT

EX = ROOT / "06_实验与结果"
LIGHT = "#A9B7C6"


def prepare():
    summary = json.loads((EX / "records/E027/summary.json").read_text("utf8"))
    with (EX / "reviews/R123/totals.csv").open(encoding="utf8", newline="") as f:
        data = {r["family"]: {k: int(v) for k, v in r.items() if k != "family"}
                for r in csv.DictReader(f)}
    methods = ("full", "signed", "strict")
    a = np.array([[summary["relief"][k][q] for q in ("n", "action", "useful", "lossy", "same")]
                  for k in methods])
    b = np.array([[data[k][q] for q in ("can_shrink", "obstructed", "no_change")]
                  for k in ("crater", "rim", "rough")])
    if (not (a[:, 0] == 384).all() or not (b.sum(axis=1) == 128).all()
            or not (a[:, 1] >= a[:, 2]).all() or not (a[:, 2] >= a[:, 3]).all()
            or a[0, 3] != b[:, 1].sum() or not all(data[k]["loss_blocked"] ==
            data[k]["obstructed"] == data[k]["full_loss"] for k in data)):
        raise ValueError("inconsistent samples")
    return a, b


def plot():
    theme()
    m, b = prepare()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.96))
    fig.subplots_adjust(left=.102, right=.973, top=.752, bottom=.245, wspace=.42)
    y = np.array([2, 1, 0])
    for ax, names in zip(axes, (["Full", "Signed", "Strict"], ["Crater", "Scarp", "Rough"])):
        ax.set_yticks(y, names)
        ax.tick_params(axis="y", length=0, pad=5)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", color=GRID, lw=.5)
        ax.set_ylim(-.57, 2.55)
    a, c = axes
    label(a, "a", "What improves after an update?", -.20)
    label(c, "b", "Can amplitude be recovered?", -.20)
    a.text(0, 1.015, "Preregistered losses  ·  384 scenes per method",
           transform=a.transAxes, fontsize=7, color=MUTED)
    c.text(0, 1.015, "Mixing the outputs  ·  128 scenes per terrain",
           transform=c.transAxes, fontsize=7, color=MUTED)
    a.set_xticks([0, 96, 192, 288, 384])
    a.set_xlim(0, 384)
    c.set_xticks([0, 32, 64, 96, 128])
    c.set_xlim(0, 128)
    a.barh(y, m[:, 1], height=.56, color=LIGHT)
    a.barh(y, m[:, 2], height=.56, color=BLUE)
    for yi, (_, act, useful, _, _) in zip(y, m):
        a.text(act+6, yi, f"{useful} of {act} updates", va="center", fontsize=6.9,
               color=INK, bbox=dict(fc="white", ec="none", pad=.5))
    a.set_xlim(0, 415)
    left = np.zeros(3, int)
    for k, color in enumerate((BLUE, RED, GRID)):
        c.barh(y, b[:, k], left=left, color=color, height=.56)
        for row, yi in enumerate(y):
            n = b[row, k]
            pos = left[row]+n/2
            if n < 9:
                c.plot([pos, pos], [yi+.28, yi+.35], color=color, lw=.65)
                c.text(pos, yi+.40, str(n), ha="center", va="center", color=RED, fontsize=7.2)
            else:
                c.text(pos, yi, str(n), ha="center", va="center", color=INK if k == 2 else "white",
                       fontsize=7.4, weight="bold")
        left += b[:, k]
    for ax, colors, labels in [(a, [BLUE, LIGHT], ["Both thresholds met", "Other updates"]),
                               (c, [BLUE, RED, GRID], ["Possible", "Blocked", "No change"])]:
        ax.legend([Patch(color=col, linewidth=0) for col in colors], labels,
                  ncols=len(colors), loc="upper center", bbox_to_anchor=(.48,-.226),
                  borderaxespad=0, fontsize=7, columnspacing=1.15, handlelength=1,
                  handletextpad=.41)
    name = "selectivity27"
    folder = ROOT / "local/rehearsal/plot27"
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg"):
        fig.savefig(folder / (name+"."+ext), facecolor="white")
    fig.savefig(Path(__file__).with_name(name+".png"), dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot()
