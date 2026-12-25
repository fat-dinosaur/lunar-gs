"""Artificial pressure-only packages. Never load a real prediction or a reference file."""
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .inputs import AXIS, METHODS, ORBITS, _encode, _identity
from .score import shift_summary

HERE = Path(__file__).resolve().parent
SEED = 14012


def artificial(root, mode="mixed"):
    """Invent 1,015 frames of 2..5 spots and all 4,202 intra-frame pairs."""
    rng = np.random.default_rng(SEED)
    sizes = [2]*548+[3]*116+[4]*51+[5]*300
    rng.shuffle(sizes)
    rows, refs = [], {}
    east, south = np.meshgrid(AXIS, AXIS)
    seq = 0
    for i in range(436):
        orbit = ORBITS[0 if i < 16 else 1+(i-16)//28]
        key = f"{i+1:03d}"
        n = 3 if i < 143 else 2
        keys, pairs = [], []
        for _ in range(n):
            ids = [f"{orbit}/{seq}/{s+1}" for s in range(sizes[seq])]
            pairs.extend(combinations(ids, 2))
            keys.extend(ids)
            seq += 1
        inv = 16*(16 if i < 16 else 28)*len(pairs)
        pos = dict(key=key, site="synthetic-"+key, point_keys=keys, orbit=orbit, frames=n, same_edges=len(pairs))
        b = dict(position=pos, job_sha256="1"*64, methods=list(METHODS), axes=["south", "east"],
                 role="evaluation", schema="E014.image-only.1", height_unit="m", kernel="P1-uniform-disc",
                 diameter_m=5., pressure_radii_m=[3, 6], pressure_axis_m=AXIS.tolist())
        z = np.empty((len(keys), 10, 17, 17))
        ok = np.ones((len(keys), 17, 17), bool)
        spots = []
        empty = mode == "empty" or (mode == "mixed" and i % 31 == 1)
        for j, k in enumerate(keys):
            _, frame, slot = map(int, k.split("/"))
            refs[k] = None if mode == "mixed" and (i*5+j) % 43 == 7 else 1000*slot
            # Actual artificial surfaces are planes, for which the D5 average is the centre.
            slope = np.array([0., .08, 0., .32, .03, .06, .04, .02, .12, -.22])
            bias = np.array([0., .17, .31, .18, .11, .09, .065, .11, .035, .49])
            sign = 1 if ORBITS.index(orbit) % 2 else -1
            z[j] = -780.25+slot*(1+bias[:, None, None]+slope[:, None, None]*
                                  (sign*east+.5*south))+slot*(i % 4)*.02
            if empty:
                ok[j] = False
            elif mode == "mixed" and (i+j) % 23 == 8:
                ok[j] = east >= .75
            elif mode == "mixed" and (i+j) % 27 == 3:
                ok[j] = south >= -3
            z[j, :, ~ok[j]] = np.nan
            full = bool(ok[j, 8, 8])
            common = dict(disc_full=full, disc_m=z[j, :, 8, 8].tolist() if full else [None]*10)
            pressure = {}
            for r, u, v in ((3, 4, 13), (6, 0, 17)):
                count = int(ok[j, u:v, u:v].sum())
                circle = count == (v-u)**2
                box = circle and not (mode == "mixed" and (i+j) % 37 == 0)
                pressure[str(r)] = dict(slice=[u, v], nodes_full=count, circle_full=circle,
                                        box_full=box, interpolation_m=[0.]*10 if box else None,
                                        numerical_m=[1.e-6]*10 if box else None)
            spots.append(dict(key=k, record=frame, spot=slot, common=common,
                              common6=dict(disc_full=not empty), pressure=pressure))
        arrays = dict(key=np.array(keys), axis_m=AXIS.copy(), disc_m=z, full=ok)
        path = root/"out"/key/"pressure.npz"
        path.parent.mkdir(parents=True)
        np.savez(path, **arrays)
        descriptor = dict(sha256=sha256(path.read_bytes()).hexdigest(),
                          arrays={k: _identity(x) for k, x in arrays.items()})
        rows.append(dict(binding=b, signature=sha256(_encode(b)).hexdigest(),
                         center={"common": {"n": 0 if empty else 1}}, spots=spots,
                         same_edges=[dict(key_a=a, key_b=c, inv_weight=inv) for a, c in pairs],
                         files={"pressure.npz": descriptor}))
    return rows, refs


def benchmark(mode):
    with TemporaryDirectory(dir=HERE, prefix="synthetic-") as tmp:
        root = Path(tmp)
        rows, refs = artificial(root, mode)
        start = perf_counter()
        out = shift_summary(root, rows, refs)
        elapsed = perf_counter()-start
        print(mode, "seconds", round(elapsed, 3), "bytes", len(_encode(out)), flush=True)
        print("nominal", out["nominal"]["gain_m"][0], "weight", out["nominal"]["coverage"])
        for r, item in out["radii"].items():
            print(r, "core weight", item["weights"][9], "reversal",
                  item["orbit_disk"]["service_node_reversal"])
            for k in ("orbit_disk", "single_disk"):
                print(k, "nodes", [item[k]["service_nodes"][s]["gain_m"][0] for s in ("min", "max")],
                      "continuous", [v[0] for v in item[k]["service_outer_m"]])
        return out


def digest_report():
    reports = {}
    for mode in ("full", "mixed", "empty"):
        out = benchmark(mode)
        encoded = _encode(out)
        r = dict(bytes=len(encoded), sha256=sha256(encoded).hexdigest(),
                 nominal_m=out["nominal"]["gain_m"][0], weight=out["nominal"]["coverage"])
        for k, v in out["radii"].items():
            s = v["orbit_disk"]
            r[k] = dict(core_weight=v["weights"][out["weight_fields"].index("core")],
                        max_lost=s["max_lost_weight_nodes"], max_recovered=s["max_recovered_weight_nodes"],
                        nodes_m=[s["service_nodes"][label]["gain_m"][0] for label in ("min", "max")],
                        outer_m=[a[0] for a in s["service_outer_m"]],
                        reversal=s["service_node_reversal"], robust=s["service_reversal_via_core"])
        reports[mode] = r
    return dict(seed=SEED, kind="artificial", contrast="prior minus gs, common D5", reports=reports)


if __name__ == "__main__":
    import argparse
    arg = argparse.ArgumentParser()
    arg.add_argument("--save", action="store_true")
    options = arg.parse_args()
    expected = HERE/"synthetic.json"
    summary = _encode(digest_report())
    if options.save:
        with expected.open("xb") as f:
            f.write(summary)
    elif expected.read_bytes().replace(b"\r\n", b"\n") != summary:
        raise ValueError("different artificial replay")
