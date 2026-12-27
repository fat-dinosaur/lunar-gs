"""R160. Draw a post hoc illustration of E032. Existing, verified A cache only."""
import argparse
from contextlib import chdir
import csv
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RECORDS = ROOT / "06_实验与结果/records/E032"
REPLAY = ROOT / "06_实验与结果/replication/E032"
BUILD = HERE / "build"
for key in ("OPENBLAS", "MKL", "OMP", "BLIS", "NUMEXPR"):
    os.environ[key + "_NUM_THREADS"] = "1"
os.environ["MPLCONFIGDIR"] = str(BUILD / "mpl")
os.environ["MPLBACKEND"] = "Agg"


def offline(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
        raise PermissionError("Offline only")


sys.addaudithook(offline)
import psutil

proc = psutil.Process()
if hasattr(proc, "cpu_affinity"):
    proc.cpu_affinity(proc.cpu_affinity()[:1])

import numpy as np

PIDS = ("M188670665RC", "M188684964RC")
SCENARIOS = {"base": (0, 0), "east": (2, 0), "west": (-2, 0),
             "north": (0, 2), "south": (0, -2)}
WINDOWS = range(-7, 8)
EXAMPLES = (0, 2)
MANIFEST = "e782f3b4dd2f30fa17da8f4bd6dc1e671aaa5599f0701e26cf7a550bfbc44b1f"


def check(ok, why):
    if not ok:
        raise ValueError(why)


def pinned(path, digest):
    data = path.read_bytes().replace(b"\r\n", b"\n")
    check(sha256(data).hexdigest() == digest, "E032 identity mismatch: " + path.name)
    return data


def archive():
    manifest = json.loads(pinned(RECORDS / "manifest.json", MANIFEST))
    digests = manifest["inputs"]
    summary, csv_bytes = [pinned(RECORDS / key, manifest["outputs"][key])
                          for key in ("summary.json", "trials.csv")]
    summary = json.loads(summary)
    rows = list(csv.DictReader(csv_bytes.decode().splitlines()))
    check([int(row["k"]) for row in rows] == list(WINDOWS), "wrong window set")
    panels = {}
    for k, row in zip(WINDOWS, rows, strict=True):
        path = REPLAY / f"windows/k{k+7:02d}.json"
        record = json.loads(pinned(path, digests[path.relative_to(ROOT).as_posix()]))
        panels[k] = record
        check(record["k"] == k and record["status"] == "reject" and row["compatible"] == "0"
              and set(record["curves"]) == set(SCENARIOS), "wrong panel")
        for name, shift in SCENARIOS.items():
            c = record["curves"][name]
            check(c["k"] == k and c["shifts"] == [[0, 0], list(shift)]
                  and c["status"] == "reject" and c["reasons"] == ["no_sample_witness"]
                  and not c["high"] and c["possible"] == c["unknown"] == 0
                  and 0 < c["valid_score"] <= c["n"] and c["max_score"] < .96,
                  "E032 result differs")
            expected = {key: c[key] for key in ("n", "valid_score", "unknown", "possible",
                                                "peaks", "max_score", "first_max_m")}
            expected.update(high_count=0, no_witness=1, **{"pass": 0})
            for key, value in expected.items():
                check(abs(float(row[name + "_" + key]) - value) <= 5.01e-13, "CSV " + key)
    for name in SCENARIOS:
        curves = [r["curves"][name] for r in panels.values()]
        s = summary[name]
        check(all(sum(c[key] for c in curves) == s[key] for key in ("n", "valid_score"))
              and s["max_score"] == max(c["max_score"] for c in curves)
              and s["pass"] == s["high_count"] == s["possible"] == s["unknown"] == 0
              and s["no_witness"] == 15, name)
    check(summary["all_n"] == sum(summary[n]["n"] for n in SCENARIOS) == 944065
          and summary["all_valid_score"] == sum(summary[n]["valid_score"] for n in SCENARIOS)
          == 821297 and summary["compatible"] == 0 and summary["all_no_witness"] == 75,
          "inconsistent denominators")
    check([k for k in WINDOWS if panels[k]["curves"]["base"]["max_score"]
           == summary["base"]["max_score"]] == [2], "nominal maximum changed")
    return panels, summary, digests


def read_pair(source, digests):
    # Check the imported E032 implementation before using its read-only entry points.
    modules = {"primary_pilot": "fetch32 scan32",
               "primary_screen": "__init__ adapter screen",
               "primary_reader": "__init__ geometry reader spec verify",
               "repeat_projection": "__init__ _source forward rays",
               "repeat_geometry": "optics pinned runtime", "reiner_orbit": "runtime"}
    for group, files in modules.items():
        for stem in files.split():
            name = f"04_月球数据/{group}/{stem}.py"
            pinned(source / name, digests[name])
    receipt = REPLAY / "receipt.json"
    data = pinned(receipt, digests[receipt.relative_to(ROOT).as_posix()])
    cache = source / "local/observations/E032"
    check(cache.resolve() == cache and (cache / "receipt.json").read_bytes() == data,
          "requires the registered E032 cache")
    sys.path.insert(0, str(source / "04_月球数据/primary_pilot"))
    sys.path.append(str(source / "local/pkg/Lib/site-packages"))
    with chdir(source):  # CSPICE expects relative, ASCII kernel paths.
        import scan32
        import fetch32
        check(scan32.ROOT == source and scan32.CACHE == cache and scan32.PIDS == PIDS
              and scan32.THRESHOLD == .96 and scan32.CONTRAST == .003, "wrong source")
        cameras, boxes, sources = scan32.inputs()
        check(tuple(cameras) == tuple(sources) == PIDS and tuple(boxes) == tuple(WINDOWS),
              "unexpected plan")
    return cameras, boxes, sources, fetch32.getblock


# Pixel centres are half a metre apart. Include both boundaries so that the
# original 7 x 7 and 6 x 6 samples can be read directly from the plotted arrays.
AXIS = np.linspace(-64., 64., 257)


def resample(source, panels, digests):
    cameras, boxes, sources, getblock = read_pair(source, digests)
    from primary_reader.geometry import project_if
    from primary_screen.screen import PHASES, _batch, grid
    import scan32

    planes = {}
    details = []
    for k in EXAMPLES:
        blocks = {p: getblock(p, boxes[k][p], sources[p]) for p in PIDS}
        c = panels[k]["curves"]["base"]
        h = np.array([0., c["first_max_m"]])
        check(np.isin(h, grid(k)).all(), "outside registered labels")
        corr, contrast, _, _, flags = _batch(k, cameras, blocks, h, scan32.SHIFTS[0])
        check(not flags.any(), "unsupported original sample")
        for j, label in enumerate(h):
            pair = []
            images = {}
            for pid in PIDS:
                block = blocks[pid]
                check(block.packed_sha256 == panels[k]["quality"][pid]["sha256"],
                      "native rectangle mismatch")
                hit, sample = project_if(block, cameras[pid], AXIS[None, :],
                                         (256*k + AXIS[::-1])[:, None], label, min_margin=64.)
                a = sample.signal
                check(hit.valid.all() and sample.valid.all() and np.isfinite(a).all(),
                      "invalid point in plotted area")
                pair.append(a)
                images[pid] = dict(n=a.size, minimum=a.min(), maximum=a.max(), mean=a.mean(),
                                   sha256_1e9=sha256(np.rint(a*1e9).astype("<i8").tobytes()).hexdigest())
            planes[k, j] = np.stack(pair)
            phase_stats = []
            for phase, offsets in enumerate(PHASES):
                ix = 2*np.array(offsets)
                q = planes[k, j][:, 128 - ix[:, None], 128 + ix[None, :]].reshape(2, -1)
                r = np.corrcoef(q)[0, 1]
                rms = q.std(axis=1)
                check(abs(r-corr[j, phase]) < 1e-12 and abs(min(rms)-contrast[j, phase]) < 1e-12,
                      "plot does not recover registered anchors")
                phase_stats.append(dict(n=q.shape[1], correlation=r, rms_A1_A2=rms.tolist()))
            score = float(min(corr[j])) if min(contrast[j]) >= .003 else None
            if j:
                check(score is not None and abs(c["max_score"]-score) < 1e-12,
                      "peak disagrees with E032")
            details.append(dict(k=k, north_m=256*k, radial_label_m=label, score=score,
                                grids=phase_stats, view=images))
        del blocks
    scan32.inputs.cache_clear()
    return planes, details


IF_RANGE = (.020, .080)
W, H = 183, 204  # final double-column size, mm
INK, MUTED = "#18262e", "#405461"
BLUE, RUST, TEAL = "#135a8b", "#a84b0c", "#006057"
RULE = "#b9c7ca"


def draw(planes, details, panels, summary, zh):
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    mpl.rcParams.update({"font.family": ["Arial", "Microsoft YaHei"] if zh else ["Arial"],
                         "font.size": 7.3, "text.color": INK, "axes.labelcolor": INK,
                         "axes.linewidth": .55, "axes.edgecolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED,
                         "xtick.major.width": .55, "ytick.major.width": .55,
                         "xtick.major.size": 2, "ytick.major.size": 2,
                         "svg.fonttype": "none", "svg.hashsalt": "R160-E032",
                         "pdf.fonttype": 42, "image.composite_image": False,
                         "path.simplify": False})
    f = plt.figure(figsize=(W/25.4, H/25.4), dpi=150, facecolor="white")

    def tr(cn, en):
        return cn if zh else en

    def text(x, y, s, size=7.3, color=INK, weight="normal", ha="left"):
        f.text(x/W, 1-y/H, s, size=size, color=color, weight=weight, va="center", ha=ha)

    def line(x, y, a, b, color=RULE, lw=.55, style="-"):
        f.add_artist(Line2D([x/W, a/W], [1-y/H, 1-b/H], transform=f.transFigure,
                            color=color, lw=lw, ls=style, solid_capstyle="butt"))

    def axes(x, y, w, h):
        return f.add_axes([x/W, 1-(y+h)/H, w/W, h/H])

    def header(x, y, letter, title):
        text(x, y, letter, 9.5, weight="bold")
        text(x+5.2, y, title, 8.2, weight="bold")

    def signed(v, n=3):
        return f"{v:.{n}f}".replace("-", "−")

    side = 42
    gutter = 1.5
    for col, (k, x) in enumerate(zip(EXAMPLES, (3.5, 94.0))):
        w = 2*side + gutter
        if k == 0:
            header(x, 4.4, "a", tr("固定中心窗    k = 0", "Fixed centre    k = 0"))
        else:
            header(x, 4.4, "b", tr("名义最高分窗（事后选取）   k = +2",
                                     "Highest nominal score (post hoc)    k = +2"))
        for i, pid in enumerate(PIDS):
            text(x+side/2+i*(side+gutter), 9.6, f"A{i+1}    {pid}", 7.2, ha="center")
        for j, top in enumerate((12.4, 62.7)):
            entry = details[2*col+j]
            check(entry["k"] == k, "panel order")
            for cam, a in enumerate(planes[k, j]):
                ax = axes(x+cam*(side+gutter), top, side, side)
                ax.imshow(a, origin="upper", extent=(-64.25, 64.25, -64.25, 64.25),
                          cmap="gray", vmin=IF_RANGE[0], vmax=IF_RANGE[1], interpolation="none")
                ax.set(xlim=(-64, 64), ylim=(-64, 64))
                ax.set_axis_off()
                if j:
                    for sign in (-1, 1):
                        xs = sign*np.array([64., 57.])
                        ax.plot(xs, [0, 0], color="white", lw=2.2, solid_capstyle="butt")
                        ax.plot(xs, [0, 0], color=INK, lw=1, solid_capstyle="butt")
            y = top+side+3.6
            h = entry["radial_label_m"]
            text(x, y, "h = " + ("0" if h == 0 else f"{h:+g}") + " m", 7.5, weight="bold")
            for idx, grid_name in enumerate(("7×7", "6×6")):
                r = entry["grids"][idx]["correlation"]
                text(x+20+23*idx, y, f"r({grid_name}) = {signed(r)}", 7.1, MUTED)
            text(x+w, y, "S = "+signed(entry["score"]), 7.5, TEAL, "bold", "right")

    # One radiometric scale and one map-coordinate scale for all eight views.
    text(3.5, 116, tr("上北  右东", "N up, E right"))
    line(23, 116, 23+side/4, 116, INK, 1.45)
    for x in (23, 23+side/4):
        line(x, 115, x, 117, INK, .8)
    text(35.5, 116, "32 m")
    text(49, 116, tr("窗宽 128 m（投影坐标）", "128 m window (map coordinates)"))
    text(94, 116, tr("线性 I/F", "Linear I/F"), weight="bold")
    ramp = axes(110, 113.9, 45, 2.4)
    ramp.imshow(np.linspace(0., 1., 256)[None], aspect="auto", interpolation="nearest",
                cmap="gray", extent=(*IF_RANGE, 0., 1.))
    ramp.set(yticks=[], xticks=[.02, .04, .06, .08], xticklabels=["0.02", "0.04", "0.06", "0.08"])
    ramp.tick_params(length=1.3, pad=1.5, labelsize=6.8)
    text(179.5, 116, tr("两端截色", "Clipped tails"), 7, MUTED, ha="right")

    # No fitting. Read the same centre row at the two nominal maximizing labels.
    header(3.5, 125.5, "c", tr("下排影像的东西向 I/F 剖面（两侧短线处）",
                               "East–west I/F profiles at the edge ticks in the lower row"))
    for i, (colour, style) in enumerate(((BLUE, "-"), (RUST, (0, (3, 1.5))))):
        x = 142+21*i
        line(x, 125.5, x+8, 125.5, colour, 1.1, style)
        text(x+10, 125.5, f"A{i+1}", 7.5, colour, "bold")
    for k, x in zip(EXAMPLES, (3.5, 94.0)):
        ax = axes(x+9.5, 129.8, 75., 15.8)
        for i, a in enumerate(planes[k, 1]):
            ax.plot(AXIS, a[128], color=(BLUE, RUST)[i], lw=.82,
                    ls=("-", (0, (3, 1.5)))[i])
        ax.set(xlim=(-64, 64), xticks=[-64, -32, 0, 32, 64], ylim=(.015, .085),
               yticks=[.02, .05, .08])
        check(np.all((planes[k, 1][:, 128] >= .015) & (planes[k, 1][:, 128] <= .085)),
              "transect clipped")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#d9e0e2", lw=.45)
        ax.tick_params(labelsize=6.8, pad=1.4)
        ax.set_axisbelow(True)
        text(x+45, 152.9, tr("东向距离 (m)", "Easting (m)")+"   ·   "+("k = 0" if k == 0 else "k = +2"),
             ha="center")

    header(3.5, 161.2, "d", tr("各窗最高分 S（第二轨查询偏移）", "Maximum S per window and A2 query shift"))
    text(132, 161.2, tr("窗口编号 k", "Window k"), 7.2, MUTED, ha="right")
    header(138, 161.2, "e", tr("各情景最高分与门槛", "Maxima vs threshold"))
    palette = LinearSegmentedColormap.from_list("score", ["#f3f7f6", "#add7cd", "#26786f", "#004c48"])
    norm = Normalize(.3, .9)
    left, step = 19, 7.6
    for i, k in enumerate(WINDOWS):
        chosen = k in EXAMPLES
        text(left+(i+.5)*step, 166.5, str(k).replace("-", "−"), 7.2,
             INK if chosen else MUTED, "bold" if chosen else "normal", "center")
    text(177, 166.5, "0.96", 7.2, RUST, "bold", "center")
    for tick, value in zip((151, 161, 171), ("0.70", "0.80", "0.90")):
        text(tick, 166.5, value, 7.0, MUTED, ha="center")
        line(tick, 169.3, tick, 192.6, "#dbe2e4", .45)
    names = tr(["名义", "东 2 m", "西 2 m", "北 2 m", "南 2 m"],
               ["Nominal", "E  2 m", "W  2 m", "N  2 m", "S  2 m"])
    for j, (name, caption) in enumerate(zip(SCENARIOS, names, strict=True)):
        y = 171.5+j*4.7
        text(3.5, y, caption, 7.1, weight="bold" if not j else "normal")
        for i, k in enumerate(WINDOWS):
            score = panels[k]["curves"][name]["max_score"]
            x = left + i*step
            colour = palette(norm(score))
            line(x+.1, y, x+step-.1, y, colour, 4.5*72/25.4)
            rgb = np.array(colour[:3])
            luminance = np.where(rgb < .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4) @ [.2126, .7152, .0722]
            text(x+step/2, y, f"{score:.2f}", 7.0, "white" if luminance < .18 else "black",
                 "bold" if k in EXAMPLES else "normal", "center")
        best = summary[name]["max_score"]
        text(138, y, f"{best:.3f}", 7.3, TEAL, "bold")
        x = 151 + (best-.7)*100
        line(151, y, 179.5, y)
        line(x, y, 177, y, TEAL, .9)
        f.add_artist(Line2D([x/W], [1-y/H], transform=f.transFigure, marker="o", ms=3.2, color=TEAL))
    line(177, 169.3, 177, 192.6, RUST, .9, (0, (2, 1)))
    line(3.5, 194.2, 179.5, 194.2)
    text(3.5, 197.1, tr("S 取两组跨轨相关的较小值。75 组均未达 0.96，15 窗均拒判。h 相对半径 1,737,400 m 的参考球，非实测高程。亮度受照明影响。",
                        "S = lower of two A1–A2 correlations. All 75 maxima < 0.96. No window passed. Trial h is relative to the 1,737,400 m sphere."), 7.0)
    text(3.5, 201.3, tr("LROC NAC   ·   PDS CDR   ·   同一候选球面重采样，非正射图", "LROC NAC   ·   PDS CDR   ·   No measured heights or orthorectification   ·   Illumination affects I/F"),
         7.0, MUTED)
    text(179.5, 201.3, "NASA/GSFC/IM", 7, MUTED, "bold", "right")
    return f


def exported(f, fmt):
    b = BytesIO()
    metadata = {"Date": None} if fmt == "svg" else {"CreationDate": None} if fmt == "pdf" else {}
    f.savefig(b, format=fmt, dpi=300, metadata=metadata)
    result = b.getvalue()
    if fmt == "svg":
        result = b"\n".join(s.rstrip() for s in result.splitlines()) + b"\n"
    return result


def check_svg(data, planes):
    """Check embedded, quantized views independently of the SVG viewer."""
    from base64 import b64decode
    from xml.etree import ElementTree
    from matplotlib import colormaps, colors
    from PIL import Image

    images = ElementTree.fromstring(data).findall(".//{*}image")
    check(len(images) == 9, "expected eight views and one I/F scale")
    norm = colors.Normalize(*IF_RANGE)
    for node, plane in zip(images[:8], np.concatenate(list(planes.values())), strict=True):
        uri = node.attrib["{http://www.w3.org/1999/xlink}href"]
        check(uri.startswith("data:image/png;base64,"), "external SVG image")
        with Image.open(BytesIO(b64decode(uri.split(",", 1)[1]))) as image:
            target = colormaps["gray"](norm(plane), bytes=True)
            check(np.array_equal(np.asarray(image), target), "view order, orientation or scale")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=Path("."),
                        help="relative path to the repository containing verified E032 inputs")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="compare public outputs in memory")
    modes.add_argument("--records-only", action="store_true", help="check public tables without a cache")
    args = parser.parse_args()
    check(not args.source_root.is_absolute(), "relative source root required")
    panels, summary, digests = archive()
    if args.records_only:
        print("E032 public records: 75 rejected curves, 821297 / 944065 scored, no pixel access")
        return
    planes, details = resample(args.source_root.resolve(), panels, digests)
    for entry in details:
        for i, pid in enumerate(PIDS):
            image = planes[entry["k"], int(entry["radial_label_m"] != 0)][i]
            entry["view"][pid].update(below=int((image < IF_RANGE[0]).sum()),
                                      above=int((image > IF_RANGE[1]).sum()))
    payload = dict(manifest_sha256_lf=MANIFEST, products=PIDS, grid_spacing_m=.5,
                   grid_shape=[257, 257], linear_IF=IF_RANGE, cases=details)
    products = {"views.json": (json.dumps(payload, indent=2, allow_nan=False)+"\n").encode()}
    import matplotlib.pyplot as plt
    for lang in ("zh", "en"):
        f = draw(planes, details, panels, summary, lang == "zh")
        products[f"nac-a-{lang}.svg"] = exported(f, "svg")
        check_svg(products[f"nac-a-{lang}.svg"], planes)
        if lang == "zh":
            products["nac-a-zh.png"] = exported(f, "png")
        elif not args.check:
            BUILD.mkdir(exist_ok=True)
            (BUILD / "nac-a-en.pdf").write_bytes(exported(f, "pdf"))
        plt.close(f)
    for name, data in products.items():
        path = HERE / name
        if args.check:
            current = path.read_bytes()
            if name.endswith((".json", ".svg")):
                current = current.replace(b"\r\n", b"\n")
            check(current == data, "redraw differs: " + name)
        else:
            path.write_bytes(data)
        print(name, len(data), sha256(data).hexdigest())
    print("75 curves / 4 label pairs / 8 projected images verified")
    print("peak MiB", round(getattr(proc.memory_info(), "peak_wset", proc.memory_info().rss)/2**20))


if __name__ == "__main__":
    main()
