"""Generate the pre-registered 1800 cases. No image data or new seeds are accepted."""
import os
for k in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
          "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[k] = "1"

from pathlib import Path
import csv
import io
import json
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import psutil
from camera import support, PARTS, WIDTHS, SUN, D, need
from forward import TERRAINS, MODES, packet, rays, render, truth, affine_control
from inverse import Search, candidate, FAMILIES, direct, score, H, SHAPES

FIELDS = (["g", "terrain", "condition", "width", "family"] +
          [key + str(side) for side in (7, 6) for key in ("id", "count", "ties", "train", "verify")] +
          ["wrong" + str(i) for i in range(1, 8)])


def controls(ids, search):
    out = {}
    flat, blank = affine_control(ids), affine_control(ids, True)
    cid0 = len(H)//2
    cid4 = SHAPES.index((0, 4, 0, "-"))*len(H) + cid0
    for width, inv in search.items():
        choice, error = inv.fit(flat)
        empty = inv.fit(blank)[0]
        need(all(d[0] == -1 and d[-1] is None for fam in empty for side in fam for d in side), "blank")
        ref = [direct(flat, width, cid0, s) for s in PARTS]
        tilt = [direct(flat, width, cid4, s) for s in PARTS]
        if width == 128:
            need(min(tilt) > max(ref) and np.allclose(tilt, 1., atol=1e-12, rtol=0), "analytic")
        out[str(width)] = {"flat_h0": ref, "tilt_h0": tilt, "blank_rejected": True,
                           "direct_difference": error,
                           "selected": {family: [dict(params=candidate(d[0][0]), train=d[0][3],
                                                      verify=d[0][4], ties=d[0][2]) for d in pick]
                                        for family, pick in zip(FAMILIES, choice)}}
    return out


def check_gradients():
    x = np.array([-52., -19.7, .15, 7.8, 32.7])
    y = np.array([-5.7, 17., .12, 1.6, -4.3])
    eps = .0001
    worst = 0.
    for scene in TERRAINS:
        z, a, b = truth(0, scene, x, y)
        for p, q, ref in ((eps, 0., a), (0., eps, b)):
            diff = (truth(0, scene, x+p, y+q)[0] - truth(0, scene, x-p, y-q)[0])/(2*eps)
            worst = max(worst, float(np.max(abs(diff - ref))))
    need(worst < 1e-7, "normal derivative")
    return worst


def produce():
    tic = perf_counter()
    ids, addr = support()
    inv = {w: Search(w) for w in WIDTHS}
    beam = rays(ids, 3)
    log = dict(root_max_m=0., bisect_max_m=0., min_cos=1., raw_max=0.,
               raw_checks={}, direct_max=0., anchors=addr, controls=controls(ids, inv),
               derivative_max=check_gradients(), disparity_per_m=D.tolist(),
               sun_angle_deg=float(np.degrees(np.arccos(SUN[0] @ SUN[1]))))
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(FIELDS)
    render_s = solve_s = audit_s = 0.
    count = 0
    for g in range(15):
        packet_data = packet(g)
        for terrain in TERRAINS:
            t = perf_counter()
            frames = render(g, terrain, packet_data, ids, beam, log, crosscheck=g == 0)
            render_s += perf_counter() - t
            if g == 0:
                t = perf_counter()
                check = render(g, terrain, packet_data, ids, rays(ids, 5), log)
                need(np.array_equal(np.isfinite(frames), np.isfinite(check)), "support changes")
                delta = frames[np.isfinite(frames)] - check[np.isfinite(check)]
                mx = float(abs(delta).max())
                log["raw_checks"][terrain] = [mx, float(np.sqrt(delta @ delta/len(delta)))]
                log["raw_max"] = max(log["raw_max"], mx)
                del check
                audit_s += perf_counter() - t
            for condition, image in zip(MODES, frames):
                for width in WIDTHS:
                    t = perf_counter()
                    preds, err = inv[width].fit(image)
                    solve_s += perf_counter() - t
                    log["direct_max"] = max(log["direct_max"], err)
                    for family, choice in zip(FAMILIES, preds):
                        writer.writerow([g, terrain, condition, width, family, *choice[0][0], *choice[1][0],
                                         *(score(choice, d) for d in range(1, 8))])
                    count += 1
        print("groups", g+1, "cases", count, "s", round(perf_counter() - tic, 2), flush=True)
    need(count == 1800, "denominator")
    cost = dict(total_s=perf_counter() - tic, render_s=render_s, search_s=solve_s,
                extra_quadrature_s=audit_s, peak_MiB=psutil.Process().memory_info().peak_wset/2**20,
                numpy=np.__version__, python=sys.version.split()[0])
    need(cost["peak_MiB"] < 1400., "unexpected working set")
    return stream.getvalue(), log, cost


def dump(data):
    return json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def replay(csv_text, log):
    with (HERE/"predictions.csv").open(encoding="ascii", newline="") as ref:
        biggest = changed = 0
        for a, b in zip(csv.DictReader(ref), csv.DictReader(io.StringIO(csv_text)), strict=True):
            for key in FIELDS:
                if key.startswith(("train", "verify", "wrong")) and a[key] and b[key]:
                    gap = abs(float(a[key]) - float(b[key]))
                    need(np.isfinite(gap), "nonfinite replay")
                    biggest = max(biggest, gap)
                else:
                    changed += int(a[key] != b[key])
    print("categorical differences", changed, "largest score gap", biggest, flush=True)
    need(changed == 0 and biggest < 1e-10, "prediction drift")
    prior = json.loads((HERE/"checks.json").read_text(encoding="utf-8"))
    for k in ("raw_max", "min_cos", "direct_max", "root_max_m", "bisect_max_m", "derivative_max"):
        need(abs(log[k] - prior[k]) < 1e-10, "numeric review " + k)
    need(log["anchors"] == prior["anchors"], "support drift")


if __name__ == "__main__":
    need(sys.argv[1:] in ([], ["--record"]), "run.py [--record]")
    raw, log, times = produce()
    print(times, flush=True)
    if "--record" in sys.argv:
        for file, body in (("predictions.csv", raw), ("checks.json", dump(log)), ("cost.json", dump(times))):
            with (HERE/file).open("x", encoding="utf-8", newline="\n") as f:
                f.write(body)
    else:
        replay(raw, log)
