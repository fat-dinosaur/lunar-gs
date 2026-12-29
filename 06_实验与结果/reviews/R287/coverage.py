"""R287. Rebuild a cell-level diagnostic map. Never loads a photograph."""
from pathlib import Path
import os
import csv
import json
import runpy
from direction import np, GRID, positions

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    tmp = HERE.parents[2]/"local"/"R287"/"mpl"
    tmp.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(tmp)

from matplotlib import use
use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle


def plot():
    masks = runpy.run_path(str(HERE.parent/"R278"/"terrain278.py"))["masks"]
    tests = json.loads((HERE/"sensitivity.json").read_text(encoding="utf-8"))["results"]
    with (HERE/"cells.csv").open(encoding="utf-8") as f:
        records = list(csv.DictReader(f))
    colors = ["#f2f4f6", "#d1dde6", "#74b6c2", "#076b75"]
    ink = "#162f40"
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"],
                         "axes.unicode_minus": False, "text.color": ink})
    fig = plt.figure(figsize=(13.6, 6.3), facecolor="white")
    fig.text(.048, .918, "换灯后能跟随人工位移的地面格块很少", fontsize=19, weight="bold")
    fig.text(.048, .86, "POLAR 地形 11    /    同站左眼    /    30° → 270°    /    每格 64 × 64 px，原点在画面左上", fontsize=11)
    for col, pose in enumerate("ABC"):
        left = .05+col*.316
        ax = fig.add_axes([left, .287, .278, .472])
        lower = masks(pose)["lower"]
        rows = [r for r in records if r["pair"] == pose*2 and r["eye"] == "left"]
        trials = {(r["x"], r["y"]): r for r in tests[pose*2+"_left"]["trials"]}
        grid = np.zeros((18, 23), int)
        for i, ((x, y, _), r) in enumerate(zip(positions(GRID), rows, strict=True)):
            if (x, y) != (int(r["x"]), int(r["y"])) or int(r["complete"]) != 1:
                raise ArithmeticError("ledger mismatch")
            if not lower[y-31:y+95, x-31:x+95].all():
                continue
            t = trials.get((x, y))
            grade = 3 if t and t["passed"] else 1+int(r["accepted"])
            grid.flat[i] = grade
            if grade == 3:
                dx, dy = t["d"]
                u, v = i % 23+.5, i//23+.5
                ax.arrow(u-.28*dx, v-.28*dy, .56*dx, .56*dy, width=.063,
                         head_width=.31, head_length=.19, length_includes_head=True,
                         color="white", linewidth=0, zorder=3)
        ax.pcolormesh(np.arange(24), np.arange(19), grid, cmap=ListedColormap(colors),
                      vmin=0, vmax=3, edgecolor="white", linewidth=.55)
        ax.axis([0, 23, 18, 0])
        ax.set_aspect("equal")
        ax.set_xticks([0, 8, 16, 23], labels=[416, 928, 1440, 1888])
        ax.set_yticks([0, 6, 12, 18], labels=[32, 416, 800, 1184])
        ax.tick_params(length=0, labelsize=8, pad=4, labelcolor="#476074")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(f"{pose} 站", loc="left", fontsize=14, weight="bold", pad=8)
        count = int((grid == 3).sum())
        eligible = int((grid > 0).sum())
        ax.set_title(f"{count} / {eligible} 格", loc="right", fontsize=13, color=colors[-1], pad=8)
        print(pose, np.bincount(grid.ravel(), minlength=4))
    labels = ("支持范围未全在地面", "方向法未重复", "仅通过部分检验", "两法重复且三次增量均通过")
    for x, color, label in zip([.05, .286, .487, .692], colors, labels, strict=True):
        fig.add_artist(Rectangle((x, .173), .016, .033, color=color, transform=fig.transFigure))
        fig.text(x+.023, .19, label, va="center", fontsize=10)
    fig.text(.05, .093, "分母为整格及四周 31 px 均在 R278 双人确认地面内的格数。白箭头为方向法的表观位移，1 px 画作 0.56 格。", fontsize=10)
    fig.text(.05, .043, "事后开发诊断   ·   仅测图像响应，不能证明真实光线共址。右眼不套用左眼地面标注。", fontsize=9.5, color="#476074")
    fig.savefig(HERE/"coverage.png", dpi=132)
    plt.close(fig)


if __name__ == "__main__":
    plot()
