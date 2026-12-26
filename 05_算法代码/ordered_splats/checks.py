"""E012 controls on the independent renderer. Never invokes a native extension."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import torch
from differential import ad, adjacent_limits, analytic, changed, direction, shift, values
from ordered import composite, gsplat_inputs, official_inputs, project, render, row, scene
from sheet import tests as sheet_tests

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE/"plan.json").read_bytes())
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.backends.cuda.matmul.allow_tf32 = False


def check(ok, reason):
    if not ok:
        raise AssertionError(reason)


def serial(d):
    if isinstance(d, torch.Tensor):
        return d.detach().cpu().tolist()
    if isinstance(d, dict):
        return {k: serial(v) for k, v in d.items()}
    if isinstance(d, (tuple, list)):
        return [serial(v) for v in d]
    return d


def prepared(**cfg):
    data = scene(**cfg)
    for key in ("colors", "covariance"):
        data[key].requires_grad_()
    return data


def state(out):
    fields = ("ids", "near_ok", "visible", "radius", "start", "end", "tangent_clamped",
              "aa_floor", "present", "gate", "capped", "allowed", "active")
    # Encode integer-valued radius and tile bounds uniformly on both backends.
    fields = [out[k].to(torch.int64).flatten() for k in fields]
    return sha256(json.dumps(torch.cat(fields).tolist(), separators=(",", ":")).encode()).hexdigest()


def probe(data, mode="lift", options=None, extended=False):
    options = options or {}
    velocity = direction(data, mode)
    out = render(data, **options)
    grad = ad(data, out, velocity)
    ref, paths = analytic(data, out, velocity, w_eps=options.get("w_eps", 1.e-7))
    isdouble = grad.dtype == torch.float64
    tolerance = 2.e-7 if isdouble else 5.e-5
    check((grad-ref).abs().max() <= tolerance, mode+" analytic vs AD")
    steps = PLAN["steps"]["double" if isdouble else "float"][:]
    if extended:
        steps += ([] if not isdouble else PLAN["steps"]["float"])+PLAN["steps"]["across"]
    differences = []
    with torch.no_grad():
        for eps in steps:
            plus, minus = [render(shift(data, velocity, sign*eps), **options) for sign in (1, -1)]
            diff = (values(plus)-values(minus))/(2*eps)
            err = float((diff-grad).abs().max())
            events = sorted(set(changed(out, plus)+changed(out, minus)))
            if not events and isdouble and eps <= 1.e-5:
                check(err < tolerance, mode+" finite difference")
            differences.append(dict(step=eps, events=events, secant=diff, max_error=err))
    return serial(dict(value=values(out), ad=grad, analytic=ref, paths=paths, active=out["active"],
                       branch=state(out), limits=adjacent_limits(data, out, velocity),
                       finite=differences))


def bridge(d):
    """Project using each exported matrix and compare low-level tensor conventions."""
    homogeneous = torch.cat((d["means3D"], torch.ones_like(d["means3D"][:, :1])), dim=1)
    a = official_inputs(d)
    b = gsplat_inputs(d)
    view = homogeneous @ a["settings"]["viewmatrix"]
    clip = homogeneous @ a["settings"]["projmatrix"]
    graph = (clip[:, :2]/(clip[:, 3:]+1.e-7)+1.)*32.5-.5
    gs = (homogeneous @ b["viewmats"][0].T)[:, :3] @ b["Ks"][0].T
    projected = gs[:, :2]/gs[:, 2:]-.5
    baseline = project(d)
    out = dict(matrix_depth=float((view[:, 2]-baseline["depth"]).abs().max().detach()),
               graph_mu=float((graph-baseline["mu"]).abs().max().detach()),
               gs_mu=float((projected-project(d, w_eps=0.)["mu"]).abs().max().detach()))
    for arr in (a["settings"]["viewmatrix"], a["settings"]["projmatrix"], *a["inputs"].values()):
        check(arr.is_contiguous(), "non-contiguous adapter")
    axes = official_inputs(d, axes=True)["inputs"]
    gs_axes = gsplat_inputs(d, axes=True)
    check(torch.equal(axes["scales"], gs_axes["scales"]) and
          torch.equal(axes["rotations"], gs_axes["quats"]), "inconsistent scale inputs")
    check(max(out.values()) < (1.e-11 if view.dtype == torch.float64 else 1.e-4), "projection bridge")
    return out


def switches():
    d = scene(s=0.)
    # Exact centre projection at x=y=0. Last two are outside near plane and lateral FOV.
    d["means3D"] = torch.tensor([[0., 0., 0.], [0., 0., 1.], [0., 0., 29.9],
                                 [1000., 0., 0.]], dtype=torch.float64)
    d["colors"] = d["colors"][:4]
    d["covariance"] = d["covariance"][:4]
    d["opacity"] = torch.tensor([1., .003, 1., 1.], dtype=torch.float64)
    o = render(d)
    check(o["visible"].tolist() == [True, True, False, False] and
          o["capped"][0] and o["active"].tolist() == [0], "culling/cap/gate")
    check(o["tangent_clamped"][3, 0] and abs(float(o["A"])-.99) < 1.e-12, "clip")
    alpha = torch.tensor([.9, .95, .99, .99], dtype=torch.float64)
    out = composite(alpha, d["colors"], d["bg"], torch.arange(4))
    check(out["active"].tolist() == [0, 1] and abs(float(out["T"])-.005) < 1.e-12, "stop-before")
    return serial(dict(visible=o["visible"], radius=o["radius"], active=o["active"], capped_A=o["A"],
                       stop_active=out["active"], stopped_T=out["T"]))


def sweep():
    rows = []
    for order in ("center", "plane"):
        for sign in (1., -1.):
            for index in range(16):
                phase = (index+.35)*.5/16
                p = probe(prepared(s=.75*sign, phase=phase), options=dict(order=order))
                rows.append(dict(order=order, slope=.75*sign, phase=phase, dC=p["ad"][0],
                                 dN=p["ad"][2], count=len(p["active"]),
                                 events=[r["events"] for r in p["finite"]],
                                 max_error=max(r["max_error"] for r in p["finite"])))
    return rows


def diagnostics():
    baseline = probe(prepared(), extended=True)
    ideal = probe(prepared(), options=dict(w_eps=0., tile=False))
    known = [.530346483, .886415980, .048875147, -.000377909, .055368964]
    actual = ideal["value"][:2]+ideal["ad"]
    check(len(ideal["active"]) == 28 and max(abs(a-b) for a, b in zip(actual, known)) < 1.e-7,
          "published scalar control")
    check(all(not r["events"] for r in baseline["finite"][:2]), "main branch")
    check(abs(baseline["limits"]["upper"]-.005) < 1.e-12 and
          all("ids" in r["events"] for r in baseline["finite"][-2:]), "crossing event")
    controls = dict(baseline=baseline, ideal=ideal)
    for name, cfg, options in [
            ("ungated", {}, dict(tile=False, w_eps=0., alpha_min=0.)),
            ("reverse", {}, dict(order="reverse")), ("plane", {}, dict(order="plane")),
            ("no_lowpass", {}, dict(lowpass=0.)), ("aa", dict(aa=True), {}),
            ("narrow", dict(sigma=(.4, .35, .15)), {}), ("broad", dict(sigma=(1.9, 1.4, .15)), {}),
            ("nadir", dict(s=0.), {}), ("common", dict(common=True), {}),
            ("same", dict(same=True), {}), ("far", dict(H=3000.), {})]:
        controls[name] = probe(prepared(**cfg), options=options)
    for mode in ("material", "radial", "dilation"):
        controls[mode] = probe(prepared(), mode=mode)
    controls["exact_dilation"] = probe(prepared(), mode="dilation", options=dict(w_eps=0.))
    check(abs(controls["exact_dilation"]["ad"][0]) < 1.e-12 and
          abs(controls["same"]["ad"][2]) < 1.e-12, "invariance")
    rotated = prepared()
    matrix = torch.tensor([[.8, 0., -.6], [0., 1., 0.], [.6, 0., .8]], dtype=torch.float64)
    rotated["covariance"] = matrix @ rotated["covariance"] @ matrix.T
    controls["rotated"] = probe(rotated)
    phases = sweep()
    return dict(controls=controls, phases=phases, switches=switches(), sheet=sheet_tests(),
                bridge=bridge(prepared()))


def fp32(device):
    opts = dict(device=device, dtype=torch.float32)
    cases = {}
    for label, cfg in [("baseline", {}), ("aa", dict(aa=True)), ("common", dict(common=True)),
                       ("nadir", dict(s=0.)), ("narrow", dict(sigma=(.4, .35, .15)))]:
        cases[label] = probe(prepared(**opts, **cfg), extended=(label == "baseline"))
    repeat = [probe(prepared(**opts)) for _ in range(2)]
    keys = ("value", "ad")
    spread = max(abs(x-y) for r in repeat for key in keys
                 for x, y in zip(cases["baseline"][key], r[key], strict=True))
    with torch.no_grad():
        colors = [row(scene(**opts, bg=b))[:, 0] for b in (0., 1., .05)]
        t = colors[1]-colors[0]
        error = float((colors[2]-(colors[0]+.05*t)).abs().max())
        check(error < 5.e-6, "background linearity")
    return dict(cases=cases, repeat_spread=spread, bridge=bridge(prepared(**opts)),
                row_red=colors[2].tolist(), row_T=t.tolist(), max_bg_error=error)


def cpu():
    return dict(double=diagnostics(), float_cpu=fp32("cpu"))


def gpu():
    if torch.version.cuda is None or not torch.cuda.is_available():
        raise RuntimeError("CUDA overlay unavailable")
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(.1, (192*1024**2)/total), device=0)
    torch.cuda.reset_peak_memory_stats(0)
    c = fp32("cpu")
    g = fp32("cuda")
    torch.cuda.synchronize(0)
    reserved = torch.cuda.max_memory_reserved(0)
    check(reserved <= 192*1024**2, "allocator ceiling")
    comparisons = {}
    for name, cpu_case in c["cases"].items():
        gpu_case = g["cases"][name]
        match = cpu_case["branch"] == gpu_case["branch"]
        err = max(abs(x-y) for key in ("value", "ad") for x, y in zip(cpu_case[key], gpu_case[key], strict=True))
        if match:
            check(err < 5.e-5, "CPU vs CUDA "+name)
        comparisons[name] = dict(same_branch=match, max_value_and_ad_difference=err)
    check(comparisons["baseline"]["same_branch"], "main CPU vs CUDA branch")
    return dict(float_cpu=c, float_gpu=g, matched=comparisons,
                row_difference=max(abs(x-y) for x, y in zip(c["row_red"], g["row_red"], strict=True)),
                device=torch.cuda.get_device_name(0), peak_reserved=reserved,
                peak_allocated=torch.cuda.max_memory_allocated(0))


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("--record", action="store_true")
    arg.add_argument("--cuda", action="store_true")
    args = arg.parse_args()
    result = gpu() if args.cuda else cpu()
    result.update(torch=str(torch.__version__), cuda=torch.version.cuda, threads=torch.get_num_threads(),
                  sources={k: sha256((HERE/k).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                           for k in ("plan.json", "ordered.py", "differential.py", "sheet.py", "checks.py")})
    path = HERE/("cuda.json" if args.cuda else "cpu.json")
    if args.record:
        path.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8", newline="\n")
    else:
        old = json.loads(path.read_bytes())
        # Peak sizes vary with allocator state and are never a numerical acceptance criterion.
        for k in ("peak_reserved", "peak_allocated"):
            old.pop(k, None)
            result.pop(k, None)
        check(old == result, "not an exact same-environment replay")
    print(path.name, "OK", result["torch"], result["cuda"])


if __name__ == "__main__":
    main()
