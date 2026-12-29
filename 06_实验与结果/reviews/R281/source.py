"""R281: verify the records and read only locked POLAR Terrain 11 data."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

for thread in ("OMP", "OPENBLAS", "MKL", "BLIS", "NUMEXPR"):
    os.environ[thread + "_NUM_THREADS"] = "1"

import numpy as np
from scipy.ndimage import find_objects, label, minimum_filter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REC = HERE.parents[1] / "records"
LABELS = HERE.parent / "R278"
TOPS = tuple(range(80, 1100, 192))
WIDTH, HEIGHT = 1936, 1216
METHODS = ("raw", "photo", "PC7", "AS", "AL", "IL", "BL")
PAIRS = tuple(s + "_" + light for s in "ABC" for light in ("30", "270"))
ZONES = ("T", "P", "X", "U", "all")
LAYERS = ("all", "fine", "mid", "gross", "rescued", "both", "new", "big", "outside")
FROZEN = {
    "terrain278.py": "69e7851c74cf8bb3a27d2290c60c75bd5f2123921f7573a2263479953601307f",
    "reader1.json": "03fba7d2d838d6875d1c2bc374da8f566bfc86e54928a30e25c2560e440c6977",
    "reader2.json": "7984850f4b1775dffaf58c885d572ffd6777a3add49ff8d399352d8afbee463c",
}


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def load(path):
    return json.loads(path.read_text("utf-8"))


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def checked_text(path, digest):
    x = path.read_bytes()
    need(any(hashlib.sha256(d).hexdigest() == digest for d in (x, x.replace(b"\r\n", b"\n"))),
         "public digest " + path.name)


def locks():
    records = {}
    for n in (49, 51, 54, 56):
        sub = REC / f"E0{n}"
        m = load(sub / "manifest.json")
        need(m["id"] == f"E0{n}" and not m["dirty_inputs"], "manifest")
        for filename in (["trials.csv","summary.json"] + (["coverage.csv"] if n==49 else [])):
            checked_text(sub / filename, m["outputs"][filename])
        for j in (42, 44, n):
            path = REC / f"E0{j}" / ("scores.json" if j == 42 else "predictions.json")
            checked_text(path, m["inputs"][path.relative_to(ROOT).as_posix()])
            records[j] = load(path)
    return records


def map_zones(site):
    for name, digest in FROZEN.items():
        checked_text(LABELS / name, digest)
    sys.path.insert(0, str(LABELS))
    import terrain278
    sys.path.pop(0)
    masks = terrain278.masks(site)
    fields = [masks[k] for k in ("lower", "band", "other", "unresolved")]
    need(all(f.shape == (HEIGHT, WIDTH) for f in fields) and np.all(sum(
        f.astype(np.uint8) for f in fields) == 1), "photo partition")
    codes = sum(i * f.astype(np.uint8) for i, f in enumerate(fields))
    return codes, masks["opposed"]


class Reader:
    def __init__(self, base, photo, lab):
        self.base, self.photo = base, photo
        self.runs = {n: lab / f"e{n}" / "run" for n in (49, 51, 54, 56)}
        self.data = locks()
        self.coverage = table(REC/"E049"/"coverage.csv")
        need(len(self.coverage)==12, "E049 pairs")
        for i in (51, 54, 56):
            need(load(self.runs[i] / "predictions.json") == self.data[i], "local prediction index")
        self.archive_count = 0
        self.strips = []

    def archive(self, path, expected):
        with path.open("rb") as stream:
            need(hashlib.file_digest(stream, "sha256").hexdigest() == expected,
                 "locked array " + path.name)
        self.archive_count += 1
        return np.load(path, allow_pickle=False)

    def reference(self, site):
        with self.archive(self.base / "eval" / (site + ".npz"),
                          self.data[42][site]["reference_sha256"]) as f:
            return f["q"].astype(bool), f["depth_m"].astype(float), f["disparity_px"].astype(float)

    def pair(self, key, ref, zones):
        q, truth, disp = ref
        meta = self.data[44]["views"][key]
        name = key + ".npz"
        with self.archive(self.base / "run" / "inputs" / name, meta["input_sha256"]) as f:
            valid = f["valid_left"].astype(bool)
            fb = float(f["K"][0, 0]) * float(f["baseline_m"])
        need(q.shape == valid.shape == (HEIGHT, WIDTH) and valid[q].all() and fb > 0,
             "geometry and Q")
        need(np.all(truth[q] > 0) and np.allclose(truth[q]*disp[q], fb, atol=0, rtol=1e-12),
             "reference units")
        seeds = []
        for root, digest in ((self.base / "run" / "predictions", meta["sgbm_sha256"]),
                             (self.photo, meta["prediction_sha256"])):
            with self.archive(root / name, digest) as f:
                d, z = f["disparity_px"].astype(float), f["depth_m"].astype(float)
                need(d.shape == z.shape == q.shape, "full resolution")
                seeds.append((d, z))
        live = np.isfinite(seeds[0][0])
        need(valid[live].all() and all(np.array_equal(live, np.isfinite(t))
             for pair in seeds for t in pair), "same seed support")
        chunks = []
        for top in TOPS:
            s = slice(top, top+96)
            active = live[s]
            core = active.copy()
            core[:16] = core[80:] = False
            keep = core & q[s]
            y, x = np.nonzero(keep)
            need(np.all((x >= 400) & (x < 1904)), "E056 chart")
            ids = (top+y)*WIDTH+x
            codes, opposed = (grid[top+y, x] for grid in zones)
            truth0 = truth[s][keep]
            dref = disp[s][keep]
            primary = seeds[0][0][s][keep]
            levels = {}
            for kind, origin, (d, z) in zip(("sgbm", "photo"), ("raw", "photo"), seeds, strict=True):
                tag = f"{key}_{kind}_{top}"
                b = self.data[49]["blocks"][tag]
                with self.archive(self.runs[49] / tag / "init.npz", b["files"]["init.npz"]) as f:
                    need(np.array_equal(f["mask"], active) and active.sum() == b["kernels"]
                         and np.array_equal(f["start"], d[s][active].astype(np.float32)), tag)
                    center = f["raw"]
                    need(center.dtype == np.float32 and center.size == active.sum(), "center")
                    z0 = center[keep[active]].astype(float)
                need(np.allclose(z0*d[s][keep], fb, rtol=2e-7, atol=0) and
                     np.array_equal(abs(z0-truth0)>1, abs(z[s][keep]-truth0)>1), "rounding")
                levels[origin] = z0
            tag = f"{key}_sgbm_{top}"
            b = self.data[51]["records"][tag]
            query = keep[core]
            with self.archive(self.runs[51] / tag / "PC.npz", b["files"]["PC.npz"]) as f:
                pc = f["d"]
                need(len(pc) == core.sum() == b["n"] and
                     ((f["code"] % 4 == 0) | (pc == seeds[0][0][s][core])).all(), "PC7 support")
            tag = f"{key}_{top}"
            b = self.data[54]["blocks"][tag]
            need((b["key"], b["y"], b["queries"]) == (key, top, core.sum())
                 and b["cam"]["fx"]*b["cam"]["baseline"] == fb, "E054 identity")
            with self.archive(self.runs[54] / (tag + ".npz"), b["fields"]) as f:
                need(np.array_equal(f["active"], active), "E054 active")
            with self.archive(self.runs[54] / (tag + "_out.npz"), b["output"]) as f:
                need(np.array_equal(f["raw"], seeds[0][0][s][core]) and
                     np.array_equal(f["IP"], pc), "E051 PC7 must equal E054 IP")
                for m in METHODS[2:]:
                    val = (pc if m == "PC7" else f[m])[query]
                    need((val > 0).all() and np.isfinite(val).all(), "positive disparity")
                    need(m == "AS" or (abs(val-primary) <= .80000001).all(), "limited method")
                    levels[m] = np.where(val == primary, levels["raw"], fb/val)
            b = self.data[56]["blocks"][tag]
            with self.archive(self.runs[56] / (tag + ".npz"), b["output"]) as f:
                need((b["key"], b["y"], b["n"]) == (key, top, core.sum())
                     and np.array_equal(f["ids"], np.flatnonzero(core)), "T addresses")
                candidate = f["T"][query, :2, 0].astype(float)
                xfull = (f["X"][query, :2, 0] > 0).all(axis=1)
            need(np.all((candidate <= 0) | ((candidate >= 64) & (candidate <= 367)))
                 and ((candidate <= 0).any(axis=1) |
                      (abs(candidate[:, 1]-candidate[:, 0]) >= 3)).all(), "T slots")
            bad = abs(seeds[0][1][s][keep]-truth0) > 1
            fine = (~bad) & (abs(primary-dref) <= 1)
            self.strips.append(dict(pair=key, top=top, q=int(q[top+16:top+80].sum()),
                                    n=len(ids), fine=int(fine.sum()), gross=int(bad.sum())))
            chunks.append(dict(id=ids, zone=codes, opposed=opposed, truth=truth0, dref=dref,
                               d42=primary, dp=seeds[1][0][s][keep], fine=fine, gross=bad,
                               cand=candidate, xfull=xfull, **levels))
        data = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
        need((np.diff(data["id"]) > 0).all() and np.isfinite(data["truth"]).all(),
             "ordered unique left sites")
        for init in ("sgbm","photo"):
            recorded, = [r for r in self.coverage if r["pair"]==key and r["init"]==init]
            need(float(recorded["fb"])==fb and
                 int(recorded["fixed"])==int(recorded["intersect"])==len(data["id"])
                 and int(recorded["q"])==sum(r["q"] for r in self.strips if r["pair"]==key),
                 "E049 coverage")
        return data, fb


def groups(d):
    gross = d["gross"]
    photo = abs(d["photo"]-d["truth"]) > 1
    out = dict(all=np.ones(len(gross), bool), fine=d["fine"], mid=~gross & ~d["fine"],
               gross=gross, rescued=gross & ~photo, both=gross & photo, new=~gross & photo)
    big = np.zeros_like(gross)
    # Four-neighbours in the original left chart. The gaps between strips are empty.
    grid = np.zeros((HEIGHT, WIDTH), bool)
    grid.flat[d["id"]] = gross
    cc, _ = label(grid)
    at = cc.ravel()[d["id"]]
    inner = np.zeros_like(gross)
    for i, (y, x) in enumerate(find_objects(cc), 1):
        if max(y.stop-y.start, x.stop-x.start) <= 100:
            continue
        row, = [top+16 for top in TOPS if top+16 <= y.start < top+80]
        token = f"blob_{row}_{x.start}"
        need(token not in out and y.stop <= row+64, "block ID")
        out[token] = at == i
        inside = minimum_filter(cc[y, x] == i, 35, mode="constant", cval=0)
        loc = d["id"][out[token]]
        mask = np.zeros_like(gross)
        mask[out[token]] = inside[loc//WIDTH-y.start, loc%WIDTH-x.start]
        out[token+"_inside"] = mask
        big |= out[token]
        inner |= mask
    out.update(big=big, inside=inner, outside=gross & ~big, rim=big & ~inner,
               matched=gross & d["xfull"] & (d["cand"] > 0).all(axis=1))
    return out
