"""E012 | deterministic synthetic one-pixel probes of GraphDeco 9c5c202."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import subprocess

import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "local" / "official_probe"
PIN = json.loads((HERE / "lock.json").read_text("utf8"))


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def require(condition, why):
    if not condition:
        raise RuntimeError(why)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def initialize():
    require(Path(torch.__file__).resolve().is_relative_to(Path(os.environ["PYTHONPATH"]).resolve()),
            "Unverified torch path")
    require(torch.__version__ == "2.5.1+cu124", "Expected pinned torch")
    require(sha(ROOT / "ordered.py") == PIN["ordered_sha256"], "Check ordered.py")
    src = ROOT / ("diff-gaussian-rasterization-" + PIN["rasterizer"])
    pkg = ROOT / "objects" / "diff_gaussian_rasterization"
    require(sha(src / pkg.name / "__init__.py") == sha(pkg / "__init__.py"), "Check package")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(96 * 2**20 / torch.cuda.get_device_properties(0).total_memory)
    require(torch.cuda.get_device_capability(0) == (8, 9), "Recompile for your GPU")
    order = module("ordered", ROOT / "ordered.py")
    raster = module(pkg.name, pkg / "__init__.py")
    require(Path(raster._C.__file__).resolve() == (pkg / "_C.pyd").resolve(), "Check extension")
    return order, raster


ordered, gs = initialize()


def values(x):
    return x.detach().cpu().tolist()


def summary(cx, grad, d):
    return float(cx.detach()), float((grad[:, 2].double() * d["speed"].double()).sum())


def single_scene(kwargs, dtype, device):
    params = dict(kwargs)
    mirror = params.pop("mirror", False)
    gate = params.pop("gate", False)
    d = ordered.scene(device=device, dtype=dtype, **params)
    if mirror:
        d["view"][1].neg_()
    if gate:
        d["means3D"] = d["means3D"].new_zeros((1, 3), requires_grad=True)
        d["colors"] = d["colors"][:1].new_ones((1, 3))
        for key in ("opacity", "speed", "covariance"):
            d[key] = d[key][:1]
    return d


def layout(buffer, counts):
    """Read only requested fields at 128-byte offsets of the pinned fromChunk layout."""
    require(buffer.dtype == torch.uint8 and buffer.data_ptr() % 128 == 0, "Invalid scratch")
    pos = 0
    for n, dtype in counts:
        pos = (pos + 127) // 128 * 128
        size = n * dtype.itemsize
        require(pos + size <= buffer.numel(), "Incomplete buffer")
        yield buffer[pos:pos + size].view(dtype)
        pos += size


def trace(rgb, pixel, n):
    # The first three arrays from ImageState, first array from BinningState and
    # first array from GeometryState suffice. Never read allocation padding.
    ctx = rgb.grad_fn
    geom, bins, image = ctx.saved_tensors[-3:]
    _, h, w = rgb.shape
    x, y = pixel
    idx, tile = y*w+x, (y//16)*((w+15)//16)+x//16
    nf = ctx.num_rendered
    t, last, ranges = layout(image, [(h*w, torch.float32), (h*w, torch.int32), (2*h*w, torch.int32)])
    begin, end = values(ranges[2*tile:2*tile+2])
    require(0 <= begin <= end <= nf, "Invalid binning range")
    ids, = layout(bins, [(nf, torch.int32)])
    depth, = layout(geom, [(n, torch.float32)])
    tile_ids = ids[begin:end].long()
    z = depth[tile_ids]
    return dict(T=float(t[idx]), last=int(last[idx]), ids=values(tile_ids), n_rendered=nf,
                min_gap=float((z[1:] - z[:-1]).min()) if len(z) > 1 else None)


def official(pixel=(32, 32), axes=False, **kw):
    d = single_scene(kw, torch.float32, "cuda")
    args = ordered.official_inputs(d, axes=axes)
    colors = args["inputs"]["colors_precomp"].requires_grad_()
    engine = gs.GaussianRasterizer(raster_settings=gs.GaussianRasterizationSettings(**args["settings"]))
    rgb, radii, inv = engine(**args["inputs"])
    x, y = pixel
    rc = trace(rgb, pixel, len(colors))
    v = rgb[0, y, x]
    dm, dc = torch.autograd.grad(v, (d["means3D"], colors))
    c, dz = summary(v, dm, d)
    weights = dc[:, 0]
    active = values(weights > 0)
    rc.update(C=c, dC=dz, dC_native=float((dm[:, 2] * d["speed"]).sum()), radius=values(radii),
              active=[k for k in rc["ids"] if active[k]], A_weights=float(weights.double().sum()),
              inv=float(inv[0, y, x]))
    require(len(rc["active"]) == sum(active), "Contributors outside tile")
    return rc


def explicit(pixel=(32, 32), fp32=False, **kw):
    d = single_scene(kw, torch.float32 if fp32 else torch.float64, "cuda" if fp32 else "cpu")
    q = ordered.render(d, pixel)
    val = q["C"][0]
    dm, = torch.autograd.grad(val, (d["means3D"],))
    c, dz = summary(val, dm, d)
    ids = q["ids"]
    tile_ids = ids[q["present"][ids]]
    return dict(C=c, dC=dz, radius=values(q["radius"].int()), ids=values(tile_ids),
                active=values(q["active"]), T=float(q["T"].detach()))


def compare_branches(a, b):
    return {key: a[key] == b[key] for key in ("radius", "ids", "active")}


def observables(samples):
    lo, hi, gray = samples
    t, dt = hi["C"]-lo["C"], hi["dC"]-lo["dC"]
    a = 1.-t
    n = lo["C"]/a
    return dict(C=gray["C"], dC=gray["dC"], T=t, A=a, dA=-dt, N=n, dN=(lo["dC"]+n*dt)/a,
                closure=gray["C"]-lo["C"]-.05*t, dclosure=gray["dC"]-lo["dC"]-.05*dt)


def background(kw, axes=False):
    out = {}
    raw = {}
    for name, method, extra in (("official", official, dict(axes=axes)), ("fp64", explicit, {}),
                                ("fp32", explicit, dict(fp32=True))):
        samples = [method(bg=g, **kw, **extra) for g in (0., 1., .05)]
        out[name] = observables(samples)
        out[name]["dC_backgrounds"] = [s["dC"] for s in samples]
        out[name]["C_backgrounds"] = [s["C"] for s in samples]
        out[name]["invariant"] = all(all(compare_branches(s, samples[0]).values()) for s in samples)
        raw[name] = samples[-1]
    gpu = raw["official"]
    out["trace"] = gpu
    out["matches"] = {name: compare_branches(gpu, raw[name]) for name in ("fp64", "fp32")}
    return out


def series(main):
    rows = []
    for eps in (.004, .002, .001, .0005, .006, .01):
        pairs = [official(delta=q) for q in (-eps, eps)]
        refs = [explicit(delta=q) for q in (-eps, eps)]
        checks = [compare_branches(a, b) for a, b in zip(pairs, refs, strict=True)]
        changes = [compare_branches(a, main) for a in pairs]
        fd = (pairs[1]["C"] - pairs[0]["C"])/(2*eps)
        rows.append(dict(eps=eps, C=[a["C"] for a in pairs], fd=fd, error=fd-main["dC"],
                         dC=[a["dC"] for a in pairs], min_gap=[a["min_gap"] for a in pairs],
                         active_counts=[len(a["active"]) for a in pairs], against_fp64=checks,
                         against_zero=changes,
                         membership_equal=[sorted(a["active"]) == sorted(main["active"]) for a in pairs],
                         changed_active_sequences=[None if c["active"] else a["active"]
                                                   for c, a in zip(changes, pairs, strict=True)]))
    return rows


def handedness():
    tests = []
    for row in (31, 33):
        a = official(pixel=(32, row))
        b = official(pixel=(32, 64-row), mirror=True)
        ref = explicit(pixel=(32, row))
        tests.append(dict(row=row, C=a["C"], mirror=b["C"], dC=a["dC"], dmirror=b["dC"],
                          fp64=ref["C"], dfp64=ref["dC"], mirror_active=a["active"] == b["active"],
                          matches=compare_branches(a, ref)))
    return tests


def gate():
    t = torch.tensor(1/255, dtype=torch.float32)
    tests = []
    for a in (torch.nextafter(t, t*0), t, torch.nextafter(t, t*255)):
        v = official(opacity=float(a), gate=True, bg=0.)
        tests.append(dict(opacity=float(a), bits=int(a.view(torch.int32)), active=v["active"],
                          C=v["C"], T=v["T"], w=v["A_weights"], last=v["last"]))
    return tests


def verdict(base, fd, hand, threshold):
    g, ref = base["official"], base["fp64"]
    trace0 = base["trace"]
    errors = {k: abs(g[k]-ref[k]) for k in ("C", "dC", "A", "dA", "N", "dN")}
    checks = {
        "value_gradient": max(errors.values()) <= 2.e-5,
        "closure": max(abs(g["closure"]), abs(g["dclosure"])) <= 2.e-6,
        "background_invariant": g["invariant"],
        "fd": all(abs(row["error"]) <= 3.e-4 for row in fd[:2]),
        "main": len(trace0["active"]) == 28 and all(base["matches"]["fp64"].values()),
        "branch": all(all(c.values()) for row in fd[:2] for key in ("against_fp64", "against_zero")
                      for c in row[key]),
        "response": min(abs(g["dC"]), abs(g["dN"])) > .01,
    }
    diagnostics = dict(
        handedness=hand[1]["C"] > hand[0]["C"] and all(
            max(abs(r["C"]-r["mirror"]), abs(r["dC"]-r["dmirror"])) <= 2.e-5
            and r["mirror_active"] for r in hand),
        threshold=[bool(t["active"]) for t in threshold] == [False, True, True],
        crossing=all(not r["against_zero"][1]["ids"] for r in fd[-2:]),
    )
    return dict(primary=all(checks.values()), checks=checks, errors=errors, diagnostics=diagnostics)


def gpu_sample():
    # WDDM per-process snapshot, separate from the allocator's peak.
    query = ("Get-CimInstance -ClassName Win32_PerfRawData_GPUPerformanceCounters_GPUProcessMemory "
             f"-Filter \"Name LIKE 'pid_{os.getpid()}[_]%'\" | "
             "Select-Object DedicatedUsage,SharedUsage,TotalCommitted | ConvertTo-Json -Compress -AsArray")
    result = subprocess.run(["pwsh", "-NoProfile", "-NonInteractive", "-Command", query],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20)
    if result.returncode or not result.stdout.strip():
        return None
    rows = json.loads(result.stdout)
    return {name: sum(r[name] for r in rows) for name in ("DedicatedUsage", "SharedUsage", "TotalCommitted")}


def main(name):
    require(name.isidentifier() and name.isascii(), "Use a short ASCII name")
    result = {"schema": 1, "physical": {"C": .55, "dC": 0.}, "base": background({})}
    base = result["base"]
    result["steps"] = series(base["trace"])
    result["hand"] = handedness()
    result["threshold"] = gate()
    result["controls"] = dict(axes=background({}, axes=True), same=background({"same": True}),
                              common=background({"common": True}))
    result["decision"] = verdict(base, result["steps"], result["hand"], result["threshold"])
    torch.cuda.synchronize()
    package = Path(gs.__file__)
    result["environment"] = dict(
        torch=str(torch.__version__), py=sys.version, gpu=torch.cuda.get_device_name(0),
        extension_sha256=sha(Path(gs._C.__file__)), package_sha256=sha(package),
        ordered_sha256=sha(ROOT / "ordered.py"), graphdeco=PIN["rasterizer"], glm=PIN["glm"],
        torch_peak_bytes=torch.cuda.max_memory_allocated(), torch_reserved_peak_bytes=torch.cuda.max_memory_reserved(),
        script_sha256=hashlib.sha256(HERE.joinpath("probe.py").read_text(encoding="utf8").encode()).hexdigest())
    with (ROOT / f"{name}.json").open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(result["decision"], ensure_ascii=False))
    print(json.dumps(base["official"]))
    print(json.dumps(result["environment"]))
    print("WDDM snapshot:", gpu_sample())


if __name__ == "__main__":
    main(sys.argv[1])
