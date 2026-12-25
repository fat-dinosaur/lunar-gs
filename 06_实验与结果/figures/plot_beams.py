"""LRO paired-beam panel. Units and denominators change explicitly between rows."""
from pathlib import Path
from hashlib import sha256
import numpy as np
from plot_depth import BLUE, RED, INK, MUTED, GRID, plt, theme, save, read_json, verify_record, RECORDS


def title(ax, letter, phrase, x):
    ax.text(x, 1.10, letter, transform=ax.transAxes, fontsize=10, weight="bold", va="baseline")
    ax.text(0., 1.10, phrase, transform=ax.transAxes, fontsize=8, weight="bold", va="baseline")


def make():
    folder = RECORDS/"E008"
    verify_record(folder)
    summary = read_json(folder/"summary.json")
    effects = Path(__file__).resolve().parents[1]/"replication/E008_effect/attenuation.json"
    assert sha256(effects.read_bytes()).hexdigest() == "da6f4ea682afe2c42bd518e2bdf4541b9789a9345d146b102a093eed3b589578"
    stage = read_json(effects)["controls"]["inverse"]["all"]
    f = summary["edges"]["same"]["common_disc"]
    assert f["n"] == 696 and f["evaluated"] == stage["kept"] == 489 and f["full"] is None
    tracks = sorted(f["by_orbit"], key=int)
    theme()
    fig = plt.figure(figsize=(183/25.4, 139/25.4))
    a = fig.add_axes([.104, .585, .292, .319])
    b = fig.add_axes([.608, .585, .346, .319])
    c = fig.add_axes([.166, .141, .265, .272])
    d = fig.add_axes([.657, .141, .297, .272])

    title(a, "a", "Same-shot coverage", -.27)
    title(b, "b", "Inverse minus Gaussian MAE", -.21)
    for axis in a, b:
        axis.set_ylim(7.6, -.6)
        axis.set_yticks(range(8), tracks)
        axis.grid(axis="x", color=GRID, lw=.45)
        axis.tick_params(axis="y", length=0, pad=5)
    a.set(xlim=(0,100), xticks=(0,25,50,75,100), xlabel="Original orbit weight retained (%)")
    b.set(xlim=(-75,54), xticks=(-60,-30,0,30), xlabel="Conditional difference (mm)")
    b.axvline(0., color=INK, lw=.75)
    for i, track in enumerate(tracks):
        r = f["by_orbit"][track]
        u = r["coverage"]*100
        a.barh(i, 100, color="#E2E8EB", height=.59)
        a.barh(i, u, color=BLUE, height=.59)
        a.text(2.4, i, f"{r['evaluated']}/{r['n']}", va="center", color="white", fontsize=7, weight="bold")
        v = r["conditional"]["gain_m"]["inverse"]*1000
        col = BLUE if v > 0 else RED
        b.hlines(i, 0, v, lw=2, color=col)
        b.scatter([v], [i], s=18, color=col, marker="o" if v>0 else "s", zorder=3)
        b.text(v+np.sign(v)*3.4, i, f"{v:+.1f}".replace("-", "−"), fontsize=7,
               va="center", ha="left" if v>0 else "right", color=col)

    title(c, "c", "Height-difference error", -.53)
    names = ("plane","stereo","prior","gs","inverse","joint")
    labels = ("Plane","Stereo","Prior only","Gaussian","Inverse","Joint")
    c.set(xlim=(.807,.982), ylim=(5.55,-.55), yticks=range(6), yticklabels=labels,
          xticks=(.82,.86,.90,.94,.98), xlabel="Conditional MAE (m)")
    c.tick_params(axis="y", length=0, pad=5)
    c.grid(axis="x", color=GRID, lw=.5)
    stats = f["conditional"]["methods"]
    for i, m in enumerate(names):
        val = stats[m]["mae_m"]
        col = BLUE if m=="gs" else INK
        c.plot(val, i, "o", color=col)
        c.text(val+.006, i, f"{val:.3f}", fontsize=7, va="center", color=col, weight="bold" if m=="gs" else None,
               bbox=dict(facecolor="white", edgecolor="none", pad=.1))

    title(d, "d", "Where differences cancel", -.414)
    labels = ("In discs","Disc means","Height pairs","Absolute gap","Net gain")
    d.set(xlim=(0,162), ylim=(4.48,-.48), xlabel="Conditional magnitude (mm)",
          xticks=(0,50,100,150), yticks=range(5), yticklabels=labels)
    d.tick_params(axis="y", length=0, pad=5)
    d.grid(axis="x", color=GRID, lw=.5)
    for i, k in enumerate("ACDTG"):
        v = 1000*stage["conditional_m"][k]
        col = BLUE if i==4 else "#59758A" if i<3 else MUTED
        d.barh(i, v, height=.56, color=col)
        d.text(v+3, i, f"{v:.2f}" if i==4 else f"{v:.1f}", va="center", fontsize=7, color=INK)
    fig.text(.034,.029,"Labels in a give pair counts.   Panels b–d use 489 of 696 pairs.   Positive gaps in b favour Gaussian.",
             fontsize=7.1, color=INK)
    save(fig, "beams", "E008")


if __name__ == "__main__":
    make()
