"""One authorized CPU construction. No training, refit, reference, scoring or raw frame access."""
from pathlib import Path
from time import perf_counter
import argparse
import gc
import json
import math
import work82 as w
from work82 import np, make, need, evidence, api, read
import lock82


def original(folder):
    index = w.HERE.parent/"R384/support.json"
    need(evidence.sha(index) == evidence.INDEX, "index")
    doc = evidence.load(index)
    names = {"inputs": ("gray8", "rig", "core", "origins"), "proposals": ("code16", "D")}
    arrays, pins = {}, {}
    for key, take in names.items():
        p = folder/(key+".npz")
        need(not p.is_symlink() and p.is_file(), "source path")
        pins[key] = evidence.sha(p)
        need(pins[key] == doc[key]["sha256"], "source hash")
        arrays.update(evidence.selected(p, doc[key], take))
    gray, rig, origin = (arrays[k] for k in names["inputs"] if k != "core")
    np.testing.assert_allclose(origin, [[-210., 768.], [-.941, 768.]], atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(rig, [3312., 432., 4161.221, 4161.221, 1655.077, 216.186, .176252],
                               atol=1.e-10, rtol=0.)
    need(tuple(arrays["core"]) == (1394, 34, 1906, 418) and
         tuple(np.asarray(arrays["core"])+[-210, 0, -210, 0]) == w.CORE, "core")
    k = api.Stereo(2880, 432, rig[2], rig[3], rig[4]+origin[0, 0],
                   rig[5], rig[6], rig[4]+origin[1, 0])
    code = arrays["code16"]
    d = evidence.decode(code)
    valid = np.isfinite(d)
    need(np.array_equal(d, arrays["D"], equal_nan=True) and w.count(valid) == 50836 and
         w.count(d <= 209.059) == 529, "decode")
    lo = math.floor(k.fx*k.base/120.-k.offset)+1
    need(lo == -202 and abs(k.offset-209.059) < 1.e-10, "offset")
    data = make.Input(k, w.CORE, gray, d, lo, 1166)
    data.check()
    loss, prior = data.masks()
    a, b = evidence.masks(k, d)
    need(np.array_equal(a, loss) and np.array_equal(b, prior), "R387 mask")
    info = dict(camera=vars(k), core=w.CORE, offset_px=k.offset, band_y=768, input_hashes=pins,
                loss_pixels=loss.sum((1, 2)).tolist(), old_pixels=prior.sum((1, 2)).tolist(),
                d_nonpositive=w.count(d <= 209.059), outside_legacy=w.count(valid & ((d < 48) | (d > 396))))
    native = dict(code16=code, d=np.where(valid, code.astype(float)/16., np.nan), D=d,
                  z=k.fx*k.base/d, loss=loss, old=prior)
    return data, info, native


def send_role(folder, data, arms, cells, role, loss, prior, common):
    tick = perf_counter()
    p = w.direct(data, arms, role)
    coverage = w.direct_counts(p, cells)
    if folder is not None:
        folder.mkdir()
        evidence.pack(folder/"direct.npz", **p)
    seed, check = w.build(data, p, folder)
    info = dict(direct=coverage, audit=check, lift_io_checks_s=perf_counter()-tick)
    for band, var in ([("main", .30), ("small", .125**2)] if role in ("group", "pin")
                      else [("main", .30)]):
        info[band] = {}
        for i, side in enumerate(w.SIDE):
            tick = perf_counter()
            view, trace = read.render(data.camera, seed, i, loss[i], variance=var)
            trace["render_s"] = perf_counter()-tick
            if role in w.FULL and band == "main":
                common[i] &= view["alpha"] >= .5
            if folder is not None:
                evidence.pack(folder/f"{band}_{side}.npz", **view)
            trace["photometry"] = w.light(data.gray[i], view, loss[i], prior[i])
            if i == 0:
                trace["center_vs_blend"] = w.displacement(data, cells, p, view)
            info[band][side] = trace
            del view
    return info


def budget(cells, arms):
    bank = arms[1]
    return {name: dict(front=w.count(mask & bank["front"]),
                       anchor_supported=w.count(mask & np.isfinite(bank["anchor"])),
                       free=w.origins(bank["free_source"], mask),
                       classic=w.origins(bank["classic_source"], mask))
            for name, mask in cells.items()}


def collect(data, folder, phase):
    start = perf_counter()
    loss, prior = data.masks()
    cells = w.domains(data)
    common = loss.copy()
    phase[0] = "shared"
    arms, cost = w.solve(data)
    info = dict(role={}, cost=cost, domains={k: w.count(m) for k, m in cells.items()},
                evidence=budget(cells, arms), group_delta=w.deltas(arms, cells))
    if folder is not None:
        evidence.pack(folder/"peaks.npz", **{k: v for k, v in arms[1].items() if k != "stats"})
    for role in w.ROLES:
        phase[0] = role
        gc.collect()
        tick = perf_counter()
        dest = folder/role if folder is not None else None
        a = send_role(dest, data, arms, cells, role, loss, prior, common)
        info["role"][role] = a
        need(a["audit"]["O_array_sha256"] == info["role"]["old"]["audit"]["O_array_sha256"],
             "original field not constant")
        a["total_s"] = perf_counter()-tick
        if folder is not None:
            w.save_json(dest/"check.json", a)
            print("sealed", role, a["audit"]["kernels"], "peak bytes", w.peak(), flush=True)
    phase[0] = "common"
    info["common_pixels"] = common.sum((1, 2)).tolist()
    if folder is not None:
        evidence.pack(folder/"common.npz", half=common)
        for role in w.ROLES:
            for i, side in enumerate(w.SIDE):
                with np.load(folder/role/("main_"+side+".npz"), allow_pickle=False) as f:
                    light = w.light(data.gray[i], f, loss[i], prior[i], common[i])
                info["role"][role]["main"][side]["common"] = light
    info["peak_bytes"] = w.peak()
    info["solve_export_seconds"] = perf_counter()-start
    return info


def run(folder):
    fixed = lock82.require_lock()
    need(not (w.HERE/"outcome.json").exists() and not (w.HERE/"failure.json").exists(), "closed")
    need(folder.name == "R384" and not folder.is_symlink() and folder.is_dir(), "R384 only")
    out = folder.with_name("R401")
    out.mkdir(exist_ok=False)
    phase = ["input"]
    try:
        begin = perf_counter()
        data, meta, native = original(folder)
        w.save_json(out/"camera.json", meta)
        evidence.pack(out/"native.npz", **native)
        del native
        info = collect(data, out, phase)
        phase[0] = "seal"
        info.update(input=meta, freeze_sha256=fixed)
        info["elapsed_s_before_hash"] = perf_counter()-begin
        w.save_json(out/"outcome.json", info)
        inv = {f.relative_to(out).as_posix(): evidence.sha(f) for f in sorted(out.rglob("*")) if f.is_file()}
        manifest = dict(study="R401", freeze_sha256=fixed, files=inv)
        w.save_json(out/"manifest.json", manifest)
        w.save_json(w.HERE/"outcome.json", info)
        w.save_json(w.HERE/"manifest.json", manifest)
        print("manifest SHA-256", evidence.sha(out/"manifest.json"))
    except Exception as exc:
        fail = dict(stage=phase[0], kind=type(exc).__name__, freeze_sha256=fixed, peak_bytes=w.peak())
        w.save_json(out/"failure.json", fail)
        w.save_json(w.HERE/"failure.json", fail)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-once", required=True, type=Path, metavar="R384")
    run(parser.parse_args().run_once)
