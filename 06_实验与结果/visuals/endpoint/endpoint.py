"""R137. A finite closed-band illustration. Run with --check to compare the exports."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
CHECK = HERE.parents[1] / "reviews/R137/check.py"
CHECK_SHA = "46e24d81063939f1ebe446db352497c51113ff7fde3feccaa8197c5a2f755b54"
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
os.environ["MPLCONFIGDIR"] = str(HERE / "build/mpl")

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.text import Text
import numpy as np

W, H = 150, 123  # mm
INK, MUTED, GREY = "#182632", "#485B69", "#C7D1D7"
BLUE, RED, TEAL = "#245B8C", "#B74417", "#006C68"
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
    "font.size": 8.5, "mathtext.fontset": "dejavuserif", "text.color": INK,
    "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "R137-N4",
    "path.simplify": False, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": .55, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "xtick.major.pad": 2.5, "ytick.major.pad": 2.5,
    "xtick.major.size": 2.4, "ytick.major.size": 2.4,
    "xtick.major.width": .55, "ytick.major.width": .55,
    "lines.solid_capstyle": "round", "legend.frameon": False,
})
A, B = math.cos(math.pi/8), math.sin(math.pi/8)
C4, c4 = 2*A, 1/(4*B)


def require(value, name):
    if not value:
        raise ValueError(name)


def signs(n):
    return -1 if (n + n//4) % 2 else 1


def curves(x):
    t = np.pi * (x + .5) / 4
    h = (A-B) * np.cos(t) + (A+B) * np.cos(3*t)
    g = (A-B) * np.cos(t) + (A+B-.5) * np.cos(3*t) - .5 * np.cos(5*t)
    return h, g


def extrema():
    # Q(u) = -8 u^5 + p u^3 - q u on [-1,1]. Oddness reduces |Q| to [0,1].
    p, q = 8 + 4*(A+B), 1 + 2*A + 4*B
    disc = math.sqrt(9*p*p - 160*q)
    roots = [math.sqrt((3*p + s*disc)/80) for s in (-1, 1)]
    points = []
    for u in [0., *roots, 1.]:
        x = 4*math.acos(u)/math.pi - .5
        value = u*((-8*u*u + p)*u*u - q)
        require(abs(value - curves(x)[1]) < 4e-15, "quintic normalization")
        points.append(dict(u=u, x=x, g=value))
    return points


def probe(j, kernel):
    """S_j = (-1)^j (Ea)(4j - 1/2). Opposite signs cancel all remaining pairs."""
    value = 2 * math.fsum(abs(kernel(r + .5, 4)) for r in range(4*abs(j)))
    return -value if j < 0 else value


def calculate():
    require(sha256(CHECK.read_bytes()).hexdigest() == CHECK_SHA, "R137/check.py revision")
    original = runpy.run_path(str(CHECK))
    original["exact"]()  # rational certificate, independent of all plotting abscissas
    require(abs(C4 - original["coeff"](4)) < 2e-15, "C4")
    critical = extrema()
    peak = max(abs(p["g"]) for p in critical)
    require(1 < peak < 1.02 < 1.193 < C4-c4, "norm ordering")
    for n in range(-128, 128):
        require(signs(n) == original["d"](n, 4) == -signs(n+4) == signs(-1-n), "integer signs")
        require(max(abs(value-signs(n)) for value in curves(n)) < 1e-12, "samples")
    for x in np.linspace(-4.5, 3.5, 129):
        t = math.pi*(x+.5)/4
        h, g = curves(x)
        require(abs(h-original["trig"](4, t)) < 3e-15, "Fourier coefficients")
        require(abs(h-g-math.cos(4*t)*math.cos(t)) < 3e-15, "vanishing correction")
    # Include both block boundaries. On -4..3 alone a_n would look like (-1)^n.
    n = list(range(-5, 5))
    d = [signs(i) for i in n]
    switched = [(-1 if i < 0 else 1)*signs(i) for i in n]
    require(d == [-1, -1, 1, -1, 1, 1, -1, 1, -1, -1] and switched[::-1] == [-s for s in switched],
            "negative half-grid")
    kernel = original["kernel"]
    js = list(range(-4, 5))
    sj = [probe(j, kernel) for j in js]
    for j, value in zip(js, sj):
        # Sum symmetrically about the half-grid probe, including the flipped samples.
        direct = (-1)**j * math.fsum((1 if m >= 0 else -1)*signs(m)*kernel(4*j-.5-m, 4)
                                     for m in range(4*j-128, 4*j+128))
        require(abs(direct-value) < 1e-14 and abs(value) < C4, "modulation")
    return dict(source="../../reviews/R137/check.py", sha256=CHECK_SHA, N=4,
                closed_band_over_pi=[-1.25, 1.25], h_over_pi=.25, period_x=8,
                t="pi*(x+1/2)/4", cosine_orders=[1, 3, 5],
                H4=[A-B, A+B, 0.], g=[A-B, A+B-.5, -.5],
                C4=C4, c4=c4, printed_peak_bound=C4-c4,
                quintic_candidates_u_nonnegative=critical, quintic_peak=peak,
                grid=dict(n=n, d=d, a=switched), probes=dict(j=js, S=sj))


def axes(fig, x, top, w, height):
    return fig.add_axes([x/W, 1-(top+height)/H, w/W, height/H])


def text(fig, x, y, s, size=8.5, color=INK, ha="left", bold=False):
    family = "Microsoft YaHei" if any("\u4e00" <= c <= "\u9fff" for c in s) else "Arial"
    return fig.text(x/W, 1-y/H, s, family=family, ha=ha, va="center", fontsize=size,
                    weight="bold" if bold else "normal", color=color)


def title(fig, x, y, letter, label):
    text(fig, x, y, letter, 10.4, bold=True)
    text(fig, x+5, y, label, 9, bold=True)


def interpolation(fig, r, zh):
    title(fig, 1.4, 4, "a", "同一组整数样本的两条插值曲线" if zh else "Two interpolants of the same samples")
    note = r"工作证明中的构造   $N=4$     闭频带" if zh else r"Working example    $N=4$    Closed band"
    text(fig, 148, 4, note + r"  $[-5\pi/4,\,5\pi/4]$", 8.2, MUTED, "right")
    ax = axes(fig, 10, 18, 135, 42)
    ax.set(xlim=(-5.125, 4.125), ylim=(-2.08, 2.08), xticks=r["grid"]["n"], yticks=range(-2, 3))
    ax.axhline(0, color=GREY, lw=.55, zorder=0)
    for sign in (-1, 1):
        level = ax.axhline(sign*r["printed_peak_bound"], ls=(0, (1.6, 2.3)), color=MUTED, lw=.85)
    x = np.linspace(-5.125, 4.125, 1185)  # 1/128, exact integer and half-integer sites
    h, g = curves(x)
    ref, = ax.plot(x, h, color=BLUE, lw=1.15, ls=(0, (4, 2)))
    poly, = ax.plot(x, g, color=RED, lw=1.25)
    dots, = ax.plot(r["grid"]["n"], r["grid"]["d"], "o", ms=4.1, mfc=INK, mec="white", mew=.55)
    labels = [("样本" if zh else "Samples") + r" $d_n$",
              ("参考" if zh else "Reference") + r" $H_4(t)$",
              ("五次构造" if zh else "Quintic") + r" $g(x)$",
              ("原印峰值下界" if zh else "Printed lower bound") + r"  $(y=\pm B)$"]
    ax.legend([dots, ref, poly, level], labels, ncol=4, loc="center",
              bbox_to_anchor=(.5, 1-11.3/H), bbox_transform=fig.transFigure, borderaxespad=0,
              prop={"family": "Microsoft YaHei" if zh else "Arial", "size": 8.1},
              columnspacing=1.55, handlelength=2.3, handletextpad=.55)
    ax.annotate(rf"$C_4 \approx {C4:.5f}$", xy=(-.5, C4), xytext=(-1.45, C4), va="center",
                ha="right", fontsize=9, color=BLUE,
                arrowprops=dict(arrowstyle="-", color=BLUE, lw=.6, shrinkA=2, shrinkB=5))
    ax.text(1.8, 1.82, rf"$\Vert g \Vert_\infty \approx {r['quintic_peak']:.5f}$",
            ha="center", va="center", color=RED, fontsize=9.5)
    ax.text(-2.2, -1.74, rf"$B=C_4-c_4 \approx {r['printed_peak_bound']:.5f}$",
            va="center", ha="center", color=MUTED, fontsize=9)
    text(fig, 147, 63.1, "$x$", 10, ha="center")
    ax.text(1.36, -1.74, r"$t=\pi(x+1/2)/4$", va="center", ha="center", color=MUTED, fontsize=9)
    text(fig, 6, 70.6, r"$g(x)-H_4(t)=-\cos(4t)\,\cos t=-\frac{1}{2}(\cos 3t+\cos 5t)$", 9.1)
    text(fig, 145, 70.6, r"$1<M_4(\pi/4)\leq \Vert g\Vert_\infty <1.02<B$", 9.1, ha="right")


def switch(fig, r, zh):
    title(fig, 1.4, 81, "b", "负半轴翻号" if zh else "Half-line sign switch")
    text(fig, 70, 80.8, r"$\min_{f(n)=a_n}\,\Vert f\Vert_\infty=C_4$", 8.7, TEAL, "right")
    grid = r["grid"]
    ax = axes(fig, 11.5, 86, 58.6, 22)
    ax.set(xlim=(-5.5, 4.5), ylim=(2.5, -.5))
    ax.set_axis_off()
    ax.axvspan(-5.5, -.5, lw=0, color="#EAF4F2")
    ax.axvline(-.5, color=TEAL, lw=.6)
    ax.axhline(.5, lw=.5, color="#A8BABF")
    for k, (key, label) in enumerate(zip(("n", "d", "a"), (r"$n$", r"$d_n$", r"$a_n$"))):
        ax.text(-6.5, k, label, va="center", ha="center", color=TEAL if k == 2 else INK, fontsize=10)
        for i, val in zip(grid["n"], grid[key]):
            s = f"{val:+d}" if k else str(val)
            ax.text(i, k, s.replace("-", "−"), fontsize=8 if k else 7.7, ha="center", va="center",
                    color=TEAL if k == 2 and i < 0 else MUTED if k == 0 else INK,
                    weight="bold" if k == 2 and i < 0 else "normal")
    text(fig, 36.7, 118.3, r"$d_n=(-1)^{n+\lfloor n/4\rfloor},\qquad a_n={\rm sgn}(n+1/2)\,d_n$",
         9, ha="center")

    title(fig, 77, 81, "c", "调制后的两侧尾部" if zh else "Opposite tails after modulation")
    ax = axes(fig, 86.8, 86, 58.2, 22)
    ax.set(xlim=(-4.5, 4.5), ylim=(-2.12, 2.12), xticks=range(-4, 5, 2))
    ax.set_yticks([-C4, 0, C4], [r"$-C_4$", "$0$", r"$C_4$"])
    for sign in (-1, 1):
        ax.axhline(sign*C4, lw=.65, color=BLUE, ls=(0, (4, 2)))
    ax.axhline(0, lw=.55, color=GREY)
    ax.plot(r["probes"]["j"], r["probes"]["S"], "D", ms=3.55, mfc=TEAL, mec="white", mew=.5)
    ax.text(-2.5, -.87, r"$S_j \to -C_4$", ha="center", va="center", fontsize=8.2, color=TEAL)
    ax.text(2.5, .87, r"$S_j \to +C_4$", ha="center", va="center", fontsize=8.2, color=TEAL)
    text(fig, 147.5, 110, "$j$", 10, ha="center")
    text(fig, 115, 118.3, r"$S_j=(-1)^j(Ea)(4j-1/2)$", 9.2, ha="center")


def check_layout(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = []
    for obj in fig.findobj(Text):
        if not obj.get_visible() or not obj.get_text().strip():
            continue
        rect = obj.get_window_extent(renderer)
        require(fig.bbox.contains(*rect.min) and fig.bbox.contains(*rect.max), "outside " + obj.get_text())
        for name, old in boxes:
            require(not rect.overlaps(old), f"overlap {name} / {obj.get_text()}")
        boxes.append((obj.get_text(), rect))
    print("Text boxes checked:", len(boxes))


def render(r, language):
    zh = language == "zh"
    fig = plt.figure(figsize=(W/25.4, H/25.4), dpi=300, facecolor="white")
    interpolation(fig, r, zh)
    switch(fig, r, zh)
    check_layout(fig)
    data = {}
    for ext in (("svg", "png") if zh else ("svg", "pdf")):
        meta = {"Date": None} if ext == "svg" else {"CreationDate": None} if ext == "pdf" else {}
        buf = BytesIO()
        fig.savefig(buf, format=ext, metadata=meta, dpi=300)
        raw = buf.getvalue()
        if ext == "svg":
            raw = b"\n".join(line.rstrip() for line in raw.splitlines()) + b"\n"
        data[f"endpoint-{language}.{ext}"] = raw
    plt.close(fig)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="regenerate and compare without overwriting")
    args = parser.parse_args()
    r = calculate()
    outputs = {"values.json": (json.dumps(r, indent=2, allow_nan=False)+"\n").encode()}
    for lang in ("en", "zh"):
        outputs.update(render(r, lang))
    for name, raw in outputs.items():
        path = HERE / name
        if args.check:
            if name.endswith(".pdf") and not path.exists():
                continue
            stored = path.read_bytes()
            if name.endswith(".svg"):
                stored = stored.replace(b"\r\n", b"\n")
            require(stored == raw, "differs: " + name)
        else:
            path.write_bytes(raw)
        print("checked" if args.check else "wrote", name, len(raw))


if __name__ == "__main__":
    main()
