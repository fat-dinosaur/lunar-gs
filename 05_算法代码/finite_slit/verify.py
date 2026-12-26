"""Predeclared synthetic probes only. No paths to imagery, elevations or optimized scenes."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import torch

import finite
import torch_op
import reference as ref

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE/"plan.json").read_bytes())
MULTI = PLAN["multi"]
SLIT = PLAN["slit"]
BOXES = MULTI["pixels_pq"]
CENTERED = [(-.5, .5, -w, w) for w in SLIT["q_half"]]


def sample(fields, x, y):
    X, Y = np.meshgrid(x, y)
    return tuple(fun(X, Y) for fun in fields)


def grid(step):
    return np.linspace(-2., 2., 1+round(4./step))


def contract(derivative, velocity):
    return (derivative*velocity[None, :, :]).sum((1, 2))


def discrete(x, y, h, c, g, camera, boxes, diag, *, fd=True):
    def run(z, color, order=6):
        return finite.render(x, y, z, color, camera, boxes, diagonal=diag, order=order)
    out = run(h, c)
    rate = contract(out["dh"], g)
    if not fd:
        return out["image"], rate
    step = 1.e-5
    dh = (run(h+step*g, c)["image"]-run(h-step*g, c)["image"])/(2.*step)
    v = np.cos(x[None, :]*1.12-y[:, None]*.35)
    dc = (run(h, c+step*v)["image"]-run(h, c-step*v)["image"])/(2.*step)
    low = run(h, c, 4)
    checks = []
    for i, detail in enumerate(out["diagnostics"]):
        low_info = low["diagnostics"][i]
        checks.append(dict(**detail, fd_height=float(abs(dh[i]-rate[i])),
                           fd_material=float(abs(dc[i]-contract(out["dc"], v)[i])),
                           image_gap=float(abs(out["image"][i]-low["image"][i])),
                           rate_gap=float(abs(rate[i]-contract(low["dh"], g)[i])),
                           image_gap_bound=detail["quadrature_image_bound"]+low_info["quadrature_image_bound"],
                           rate_gap_bound=float((detail["quadrature_height_bound"]
                                                 +low_info["quadrature_height_bound"])*np.max(abs(g)))))
    return out["image"], rate, checks


def nominal():
    """The 24 phases only re-sample x. Keep the full two-row sign comparison."""
    rows = []
    for s in SLIT["s"]:
        cam = finite.Camera(s)
        for mode in ("cy", "cx"):
            truth = ref.probe(mode)
            linear = ref.probe(mode, linear=True)
            refs = [ref.reference(truth, s, 0., box) for box in CENTERED]
            lines = [ref.reference(linear, s, 0., box) for box in CENTERED]
            phases = []
            for j in range(24):
                phase = (.17+j*.5/24.) % .5
                x = .5*np.arange(-20, 21)+phase
                y = np.array([-.5, .5])
                h, c, g = sample(truth, x, y)
                for diag in MULTI["diagonal"]:
                    vals, rates = discrete(x, y, h, c, g, cam, CENTERED, diag, fd=False)
                    phases.append(dict(j=j, phase=phase, diagonal=diag,
                                       image=vals.tolist(), rate=rates.tolist()))
            refined = []
            for step in MULTI["pitches"]:
                a = grid(step)
                h, c, g = sample(truth, a, a)
                for diag in MULTI["diagonal"]:
                    vals, rates = discrete(a, a, h, c, g, cam, CENTERED, diag, fd=False)
                    refined.append(dict(step=step, diagonal=diag, image=vals.tolist(), rate=rates.tolist()))
            rows.append(dict(s=s, mode=mode, truth=refs, linear=lines, phases=phases, refined=refined))
    return rows


def aliases():
    rows = []
    x, y = np.arange(-20, 21)*.5+.17, np.array([-.5, .5])
    base = sample(ref.probe("cy"), x, y)
    for label in ("plus", "minus"):
        alternative = ref.probe(label)
        if not all(np.array_equal(a, b) for a, b in zip(base, sample(alternative, x, y), strict=True)):
            raise AssertionError("witness sample mismatch")
    for s in SLIT["s"]:
        for box in CENTERED:
            rates = {name: ref.reference(ref.probe(name), s, 0., box) for name in ("plus", "minus")}
            lower = .5*abs(rates["plus"]["rate"]-rates["minus"]["rate"])
            rows.append(dict(s=s, half_width=box[-1], **rates, minimax_lower=lower))
    return rows


def smooth():
    fields = tuple(ref.trig(MULTI[k]) for k in ("h", "c", "g"))
    cases = []
    for s, beta in MULTI["views"]:
        targets = [ref.reference(fields, s, beta, box) for box in BOXES]
        for step in MULTI["pitches"]:
            a = grid(step)
            h, c, g = sample(fields, a, a)
            for diag in MULTI["diagonal"]:
                vals, rates, checks = discrete(a, a, h, c, g, finite.Camera(s, beta), BOXES, diag)
                for j, target in enumerate(targets):
                    bound = ref.estimates(MULTI, s, BOXES[j], step)
                    item = dict(s=s, azimuth=beta, box=j, diagonal=diag, pitch=step,
                                reference=target, value=float(vals[j]), rate=float(rates[j]),
                                image_error=float(abs(vals[j]-target["value"])),
                                rate_error=float(abs(rates[j]-target["rate"])),
                                **checks[j], **bound)
                    cases.append(item)

    summary = []
    for step in MULTI["pitches"]:
        subset = [r for r in cases if r["pitch"] == step]
        if len(subset) != 16:
            raise AssertionError("denominator")
        true = np.array([r["reference"]["rate"] for r in subset])
        est = np.array([r["rate"] for r in subset])
        diag = np.array([r["diagonal"] for r in subset])
        summary.append(dict(pitch=step, count=len(subset),
                            relative_l2=float(np.linalg.norm(est-true)/np.linalg.norm(true)),
                            opposite=int(np.sum(true*est < 0.)),
                            diagonal_rate_gap=float(np.max(abs(est[diag == "up"]-est[diag == "down"]))),
                            peak_rate=max(r["rate_error"] for r in subset),
                            peak_image=max(r["image_error"] for r in subset),
                            max_bound=max(r["height_rate_bound"] for r in subset)))
    for field in ("peak_rate", "peak_image"):
        summary[-1][field+"_order"] = .5*math.log2(summary[-3][field]/summary[-1][field])
    return dict(summary=summary, cases=cases)


def boundaries():
    a = grid(.5)
    X, Y = np.meshgrid(a, a)
    h = np.zeros_like(X)
    g = .7+.15*np.cos(X-Y)
    c = .5+.1*np.sin(.85*X+Y)
    box = [CENTERED[0]]
    # Flat nadir: the four detector edges lie exactly on chart edges.
    _, _, checks = discrete(a, a, h, c, g, finite.Camera(0.), box, "up")
    neutral = finite.render(a, a, h, np.full_like(c, .5), finite.Camera(.75), BOXES)
    rejected = []
    for name, z, boxes in (("fold", -1.7*X, box), ("partial", h, [(-2.3, .25, -.5, .5)]),
                           ("camera", h+31., box)):
        try:
            finite.render(a, a, z, c, finite.Camera(.75), boxes)
        except ValueError as exc:
            rejected.append([name, str(exc)])
    # At unit pitch, -0.6 sin(pi*x) vanishes at every node; its true derivative
    # at the origin reverses the projection, but the flat reconstruction passes.
    x = grid(1.)
    visible = finite.render(x, x, np.zeros((5, 5)), np.full((5, 5), .5), finite.Camera(.75), box)
    return dict(contact=checks[0], uniform=float(np.max(abs(neutral["dh"]))), rejected=rejected,
                hidden_fold_exact_projection_rate=1.-.45*math.pi,
                hidden_fold_discrete_coverage=visible["diagnostics"][0]["coverage"])


def bridge():
    axis = grid(.25)
    fields = tuple(ref.trig(MULTI[k]) for k in ("h", "c", "g"))
    h, c, g = sample(fields, axis, axis)
    z, material = [torch.tensor(field, dtype=torch.float64, requires_grad=True) for field in (h, c)]
    cam = finite.Camera(-.9, 37.)
    pixels = torch_op.pixels(axis, axis, z, material, cam, BOXES)
    weights = torch.tensor([.7, -.25], dtype=torch.float64)
    dh, dc = torch.autograd.grad(weights @ pixels, (z, material))
    v = torch.cos(z.detach()*3.)
    rate = float((dh*torch.from_numpy(g)+dc*v).sum())
    step = 1.e-5
    with torch.no_grad():
        values = [float(weights @ torch_op.pixels(axis, axis, z+eps*torch.from_numpy(g),
                                                   material+eps*v, cam, BOXES))
                  for eps in (step, -step)]
    return dict(rate=rate, error=abs(rate-(values[0]-values[1])/(2*step)))


def decide(report):
    failures = []

    def keep(ok, condition):
        if not ok:
            failures.append(condition)

    def oracle(row):
        keep(row["residual"] < 1.e-12 and row["refinement"] < 1.e-10 and
             row["fd_error"] < 1.e-8, "oracle tolerance")

    for row in report["nominal"]:
        keep(len(row["phases"]) == 48, "two-row denominator")
        for j, (real, interp) in enumerate(zip(row["truth"], row["linear"], strict=True)):
            oracle(real)
            oracle(interp)
            for phase in row["phases"]:
                keep(phase["rate"][j]*real["rate"] > 0., "two-row sign")
                keep(abs(phase["image"][j]-interp["value"]) < 1.e-10 and
                     abs(phase["rate"][j]-interp["rate"]) < 1.e-10, "two-row independent integral")
    for test in report["aliases"]:
        a, b = test["plus"], test["minus"]
        oracle(a)
        oracle(b)
        keep(abs(a["value"]-.55) < 1.e-12 and abs(a["value"]-b["value"]) < 1.e-12 and
             a["rate"]*b["rate"] < 0., "alias witness")
    control = report["boundary"]
    keep(len(control["rejected"]) == 3 and control["uniform"] < 1.e-10, "visibility/uniform")
    keep(report["bridge"]["error"] < 2.e-7, "torch VJP")
    for rec in report["smooth"]["cases"]:
        oracle(rec["reference"])
        keep(rec["fd_height"] < 2.e-7 and rec["fd_material"] < 2.e-7, "AD/tangent vs FD")
        keep(rec["image_gap"] <= rec["image_gap_bound"]+1.e-9 and
             rec["rate_gap"] <= rec["rate_gap_bound"]+1.e-9, "quadrature bound")
        keep(rec["image_error"] <= rec["image_bound"]+rec["quadrature_image_bound"]+1.e-9 and
             rec["rate_error"] <= rec["height_rate_bound"]+rec["quadrature_height_bound"]+1.e-9,
             "smooth error bound")
    fine = report["smooth"]["summary"][-1]
    keep(fine["peak_rate_order"] >= 1.65 and fine["relative_l2"] < .02, "convergence")
    return failures


def timing():
    fields = tuple(ref.trig(MULTI[k]) for k in ("h", "c", "g"))
    for step in MULTI["pitches"]:
        a = grid(step)
        h, c, _ = sample(fields, a, a)
        ticks = []
        for _ in range(6):
            t = time.perf_counter()
            finite.render(a, a, h, c, finite.Camera(-.9, 37.), BOXES)
            ticks.append(1000*(time.perf_counter()-t))
        print(step, "forward + Jacobians, median ms", round(float(np.median(ticks[1:])), 3))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--time", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    names = ["plan.json", "finite.py", "reference.py", "torch_op.py", "verify.py"]
    report = dict(sources={name: sha256((HERE/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                           for name in names}, torch=str(torch.__version__), numpy=np.__version__,
                  threads=torch.get_num_threads(), boundary=boundaries(), aliases=aliases(),
                  nominal=nominal(), smooth=smooth())
    report["bridge"] = bridge()
    report["failures"] = decide(report)
    result = HERE/"development.json"
    if args.record:
        result.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8", newline="\n")
    elif report != json.loads(result.read_bytes()):
        raise RuntimeError("not a same-environment replay")
    print(report["smooth"]["summary"])
    print("flags", sorted(set(report["failures"])), report["boundary"], report["bridge"])
    if report["failures"]:
        raise AssertionError("registered check failed")
    if args.time:
        timing()


if __name__ == "__main__":
    main()
