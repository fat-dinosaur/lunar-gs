"""E012 paired finite sensor and original GraphDeco forward/backward. No scene files."""
from collections import Counter
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

import torch
import numpy as np

from physical import CASES, TAU, VIEWS, integral, physical_record


HERE = Path(__file__).resolve().parent
UP = HERE.parent / "official_probe"
ROOT = HERE.parents[1] / "local" / "official_probe"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def text_digest(path):
    return hashlib.sha256(path.read_text("utf8").encode()).hexdigest()


def backend():
    loc = ROOT/"objects"/"diff_gaussian_rasterization"
    locked = json.loads((UP/"evidence.json").read_text("utf8"))["environment"]
    if (digest(loc/"_C.pyd") != locked["extension_sha256"]
            or digest(loc/"__init__.py") != locked["package_sha256"]
            or text_digest(UP/"probe.py") != locked["script_sha256"]):
        raise RuntimeError("Use the already verified local official probe and its exact extension")
    spec = importlib.util.spec_from_file_location("initial_probe", UP/"probe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


engine = backend()
ordered = engine.ordered


def f32(a):
    return float(np.float32(a))


def ulp(a):
    return float(np.spacing(np.float32(a)))


def ordered_ids(x):
    return tuple(x["ids"]), tuple(x["active"])


def branch(a, b):
    return ordered_ids(a) == ordered_ids(b) and min(a["min_gap"], b["min_gap"]) > 0.


def render(s, phase, kind, aa, delta, bg, cpu):
    spec = dict(delta=delta, s=s, phase=phase, aa=aa, bg=bg)
    d = ordered.scene(**spec) if cpu else ordered.scene(**spec, dtype=torch.float32, device="cuda")
    xyz = d["means3D"]
    if kind == "x":
        d["colors"] = (.5+.03*xyz[:, :1].detach()).repeat(1, 3)
    if cpu:
        q = ordered.render(d)
        c = q["C"][0]
        dm, = torch.autograd.grad(c, (xyz,))
        ids = q["ids"][q["present"][q["ids"]]]
        z = q["depth"][ids]
        entry = dict(ids=ids.tolist(), active=q["active"].tolist(),
                     T=float(q["T"].detach()), min_gap=float((z[1:]-z[:-1]).detach().min()))
    else:
        args = ordered.official_inputs(d)
        colors = args["inputs"]["colors_precomp"].requires_grad_()
        gs = engine.gs
        op = gs.GaussianRasterizer(raster_settings=gs.GaussianRasterizationSettings(**args["settings"]))
        rgb, radii, _ = op(**args["inputs"])
        entry = engine.trace(rgb, (32, 32), len(colors))
        c = rgb[0, 32, 32]
        dm, dc = torch.autograd.grad(c, (xyz, colors))
        mask = (dc[:, 0] > 0).tolist()
        entry.update(active=[i for i in entry["ids"] if mask[i]], radii=radii.tolist())
        if len(entry["active"]) != sum(mask):
            raise RuntimeError("Invalid saved contributor list")
    value, gradient = engine.summary(c, dm, d)
    return dict(entry, C=value, J=gradient)


def normalize(black, white):
    if not branch(black, white):
        raise RuntimeError("Unexpected change of contributors with background")
    a = 1.-(white["C"]-black["C"])
    da = black["J"]-white["J"]
    n = black["C"]/a
    return a, da, n, (black["J"]-n*da)/a


class View:
    def __init__(self, case, j, s):
        self.case, self.j, self.s = case, j, s
        self.kind, self.w, self.aa, self.norm = CASES[case]
        self.phase = (.17+j*.5/24.) % .5
        self.cache = {}
        self.phys = physical_record(s, self.w, self.kind)
        self.p0 = self.phys["P"]
        self.y0 = f32(self.p0)
        self.cal = {}
        for cpu in (False, True):
            b, w = self.raw(0., 0., cpu), self.raw(0., 1., cpu)
            a, da, n, dn = normalize(b, w)
            anchor = self.p0 if cpu else self.y0
            g = (anchor-b["C"])/b["T"]
            self.cal[cpu] = dict(bg=g if cpu else f32(g), beta=anchor/n, n0=n, anchor=anchor,
                                 A=a, dA=da, dN=dn)
        self.center = self.sample(0.)
        self.row = self.report()

    def raw(self, delta, bg, cpu=False):
        key = delta, bg, cpu
        if key not in self.cache:
            self.cache[key] = render(self.s, self.phase, self.kind, self.aa, delta, bg, cpu)
        return self.cache[key]

    def sample(self, delta, cpu=False):
        model = self.cal[cpu]
        if not self.norm:
            return self.raw(delta, model["bg"], cpu)
        b = self.raw(delta, 0., cpu)
        _, _, n, dn = normalize(b, self.raw(delta, 1., cpu))
        return dict(b, C=model["anchor"] + model["beta"]*(n-model["n0"]), J=model["beta"]*dn)

    def physical(self, delta):
        return integral(self.s, self.w, self.kind, delta)[0]

    def report(self):
        o, cpu = self.center, self.sample(0., True)
        m = self.cal[False]
        bg, beta = m["bg"], m["beta"]
        pprime, jac = self.phys["dP"], o["J"]
        mix = m["A"]*m["dN"]
        coverage = (m["n0"]-bg)*m["dA"]
        decomposition = self.raw(0., bg)["J"]-mix-coverage
        lo, hi = self.sample(-.002), self.sample(.002)
        fd = (hi["C"]-lo["C"])/.004
        direct = (pprime*jac > 0 and abs(jac) >= .005 and abs(pprime) >= .0001
                  if self.kind == "x" else pprime <= -.0001 and jac >= .005)
        flags = {
            "integral": self.phys["ok"],
            "anchor": o["C"] == self.y0 and abs(cpu["C"]-self.p0) <= 1e-12,
            "calibration": .75 <= beta <= 1.25 if self.norm else .05 <= bg <= .95,
            "direction": direct,
            "explicit": abs(jac-cpu["J"]) <= 2e-5 and jac*cpu["J"] > 0,
            "fd": abs(fd-jac) <= 4e-4,
            "branch": branch(o, lo) and branch(o, hi),
            "decomposition": abs(decomposition) <= 2e-6,
        }
        across = [self.sample(t) for t in (-.006, .006)]
        return dict(case=self.case, j=self.j, s=self.s, phase=self.phase, P=self.p0,
                    P32=self.y0, C=o["C"], C64=cpu["C"], Cp=self.raw(0., 0.)["C"], T=o["T"],
                    g=bg, beta=beta, A=m["A"], dA=m["dA"], N=m["n0"], dN=m["dN"],
                    mix=mix, coverage=coverage, decomposition=decomposition,
                    J=jac, dP=pprime, J64=cpu["J"], lo=lo["C"], hi=hi["C"], fd=fd,
                    min_gap=o["min_gap"], nactive=len(o["active"]),
                    ids=" ".join(map(str, o["ids"])), active=" ".join(map(str, o["active"])),
                    fp64_support=int(branch(o, cpu)),
                    radius_change=int(o["radii"] != lo["radii"] or o["radii"] != hi["radii"]),
                    across_fd=(across[1]["C"]-across[0]["C"])/.012,
                    across_swap=int(any(a["ids"] != o["ids"] for a in across)),
                    across_members=int(any(sorted(a["active"]) != sorted(o["active"]) for a in across)),
                    failures=" ".join(k for k, ok in flags.items() if not ok))


def paired(views, tau):
    errors = {k for v in views for k in v.row["failures"].split()}
    obs = [f32(v.physical(tau)) for v in views]
    jac = [v.row["J"] for v in views]
    r = [y-v.y0 for y, v in zip(obs, views, strict=True)]
    units = min(abs(e)/ulp(v.y0) for e, v in zip(r, views, strict=True))
    if units <= 8:
        errors.add("ulp")
    nom = sum(j*e for j, e in zip(jac, r, strict=True))
    den = sum(j*j for j in jac)
    step = nom/den if den else None
    valid = step is not None and math.isfinite(step) and abs(step) <= .01
    if not valid:
        errors.add("range")
    post = [v.sample(step) for v in views] if valid else []
    rows = {}
    for k, v in enumerate(views):
        gt = v.sample(tau)
        after = post[k] if valid else None
        fixed = branch(v.center, gt) and (valid and branch(v.center, after))
        if not fixed:
            errors.add("path")
        radius = gt["radii"] != v.center["radii"] or (valid and v.center["radii"] != after["radii"])
        rows.update({f"{key}{k}": value for key, value in
                     dict(target=v.physical(tau), sensor=obs[k], r=r[k], fixed=int(fixed),
                          after=after["C"] if valid else None,
                          physical=v.physical(step) if valid else None,
                          gap=min(gt["min_gap"], after["min_gap"]) if valid else None,
                          radius=int(radius)).items()})
    l0 = sum(e*e for e in r)
    q0 = sum((v.p0-v.physical(tau))**2 for v in views)
    l1 = sum((a["C"]-y)**2 for a, y in zip(post, obs, strict=True)) if valid else None
    q1 = sum((v.physical(step)-v.physical(tau))**2 for v in views) if valid else None
    e1 = abs(step-tau) if valid else None
    if valid:
        positive = views[0].kind == "x"
        if not (step*tau > 0 if positive else step*tau < 0):
            errors.add("step")
        if not l0 or l1 > .25*l0:
            errors.add("image")
        if not (e1 <= .99*abs(tau) if positive else e1 >= 1.01*abs(tau)):
            errors.add("height")
        if not q0 or not (q1 <= .99*q0 if positive else q1 >= 1.01*q0):
            errors.add("physical")
    return dict(case=views[0].case, j=views[0].j, tau=tau, step=step, ulp=units, L0=l0, L1=l1,
                E0=abs(tau), E1=e1, Q0=q0, Q1=q1, **rows, failures=" ".join(sorted(errors)))


def summarize(rows, views):
    errors = Counter(e for r in rows for e in r["failures"].split())
    ok = [r for r in rows if not r["failures"]]
    passing = sum(all(not row["failures"] for row in rows if row["j"] == j) for j in range(24))
    return dict(views=sum(not v["failures"] for v in views), count=len(ok), total=len(rows),
                phases=passing, failures=dict(errors), stable=len(ok) >= 72 and passing >= 12,
                swaps=sum(v["across_swap"] for v in views),
                radius=sum(v["radius_change"] for v in views),
                mismatch=sum(1-v["fp64_support"] for v in views))


def save(path, rows):
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(tag):
    if not tag.isidentifier() or not tag.isascii():
        raise ValueError("Use an ASCII identifier")
    dest = ROOT/("tangent_"+tag)
    dest.mkdir()
    phys = [physical_record(s, w, k) for s in VIEWS for k, w in (("y", .5), ("y", .25), ("y", 0.), ("x", .5))]
    save(dest/"physical.csv", phys)
    all_views, all_pairs, results = [], [], {}
    for case in CASES:
        cases, views = [], []
        for j in range(24):
            cameras = [View(case, j, s) for s in VIEWS]
            views.extend(v.row for v in cameras)
            cases.extend(paired(cameras, tau) for tau in TAU)
        results[case] = summarize(cases, views)
        print(case, results[case], flush=True)
        all_views.extend(views)
        all_pairs.extend(cases)
    save(dest/"views.csv", all_views)
    save(dest/"pairs.csv", all_pairs)
    torch.cuda.synchronize()
    report = dict(results=results, extension=digest(Path(engine.gs._C.__file__)),
                  torch=str(torch.__version__), gpu=torch.cuda.get_device_name(0),
                  numpy=np.__version__, torch_reserved=torch.cuda.max_memory_reserved(),
                  input_code={x: text_digest(HERE/x) for x in ["tangent.py", "physical.py", "protocol.md"]},
                  upstream=text_digest(UP/"probe.py"),
                  tables={x: digest(dest/x) for x in ["physical.csv", "pairs.csv", "views.csv"]})
    with (dest/"summary.json").open("x", encoding="utf8", newline="\n") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    print(report["torch_reserved"], engine.gpu_sample())


if __name__ == "__main__":
    main(sys.argv[1])
