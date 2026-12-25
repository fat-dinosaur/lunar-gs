"""Replay only the frozen 25 development tiles. No fitted or measured terrain."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import platform

import numpy as np
import scipy
import spiceypy

import a11_tiles as tiles
from a11_tiles import HERE, N, GRID, H, MID, PLAN, TileRejected, rectify
from freeze import frozen_csv
from tile_checks import enforce


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def centres():
    if (digest(HERE/"plan.json") != "ca9b25da5d7aeb84848be2199aaeaabdcc298b8339dda5d866a8c9ee2eb9c1af"
            or digest(HERE/"centres.csv") != "f53391b98674b5968d6542cb7e94b99045bf6060fd5f76d90ae1a0992071fc85"):
        raise RuntimeError("frozen inputs changed")
    text = (HERE/"centres.csv").read_text(encoding="utf-8")
    if text != frozen_csv():
        raise RuntimeError("centre generation disagrees with freeze")
    return list(csv.DictReader(io.StringIO(text)))


def anchor_check(local, pair, images, diag):
    """Separate precomputed E002 coefficients and cached CDR strip at g13 only."""
    old = tiles.build.camera.load()
    pids = PLAN["pids"]
    b, a = zip(*(tiles.build.camera.params(p, old) for p in pids))
    np.testing.assert_allclose(pair.b, b, atol=1.e-7, rtol=0)
    np.testing.assert_allclose(pair.A, a, atol=1.e-8, rtol=0)
    delta = []
    for i, pid in enumerate(pids):
        src = diag["sources"][pid]
        left, top, right, bottom = src["window_sl"]
        offset = top - tiles.nac.FIRST[pid[:-2]]
        if not 0 <= offset <= tiles.nac.HEIGHT-(bottom-top):
            raise AssertionError("g13 not in cached strip")
        folder = local/"imagery"
        meta = tiles.nac.label(folder/(pid+".lbl"))
        width = int(meta["LINE_SAMPLES"])
        # Compare only the already screened window, never read the full strip.
        with (folder/tiles.nac.strip_path(pid).name).open("rb", buffering=0) as stream:
            rows = []
            for j in range(bottom-top):
                stream.seek(((offset+j)*width+left)*2)
                rows.append(stream.read(2*(right-left)))
        raw = b"".join(rows)
        if hashlib.sha256(raw).hexdigest() != src["window_sha256"]:
            raise AssertionError("strip differs from IMG window")
        dn = np.frombuffer(raw, dtype="<i2").reshape(bottom-top, right-left)
        shifted = rectify.Pair.from_cameras(np.asarray(b)-[left, top], a)
        patch = shifted.ortho_patch(tiles.nac.to_iof(dn, meta), 0, i, N, GRID)
        check, _ = rectify.radiometry(patch, [2, 98], [.1, .9])
        np.testing.assert_allclose(check, images[i], atol=1.e-6, rtol=0)
        delta.append(float(np.max(np.abs(check-images[i]))))
    return dict(id="g13", strip_windows_equal=True, image_max_abs=delta,
                b_max_px=float(np.abs(pair.b-b).max()), A_max_px_m=float(np.abs(pair.A-a).max()))


def inspect(pair, images, model, diag):
    if not (images.shape == (2, N, N) and images.dtype == np.float32
            and np.isfinite(images).all() and images.min() >= 0 and images.max() <= 1
            and diag["n_probes"] == 349 and diag["role"] == "development"):
        raise AssertionError("unexpected image or probe coverage")
    enforce(diag["maxima"])
    axes = np.asarray(model["axes"])
    np.testing.assert_allclose(axes.T @ axes, np.eye(3), rtol=0, atol=1.e-14)
    np.testing.assert_allclose(np.linalg.det(axes), -1., rtol=0, atol=1.e-14)
    np.testing.assert_allclose(tiles.grid_to_moon(pair, model, [MID, MID, 0]),
                               model["origin_m"], rtol=0, atol=1.e-8)
    # All 40x40 target centres. Both height endpoints bound the entire affine interval.
    crh = np.array(np.meshgrid(np.arange(12, N-12), np.arange(12, N-12), [-H, H]))
    crh = crh.reshape(3, -1).T
    moon = tiles.grid_to_moon(pair, model, crh)
    cycle = tiles.moon_to_grid(pair, model, moon)
    np.testing.assert_allclose(cycle, crh, atol=1.e-8, rtol=0)
    xyz = (crh-[MID, MID, 0])*[GRID, GRID, 1]
    uv = np.stack([pair.uv(xyz, i, N, GRID) for i in (0, 1)])
    sl = tiles.native_from_esu(pair, model, diag, pair.ground(xyz))
    for i in (0, 1):
        np.testing.assert_allclose(sl[:, i], pair.native(uv[i], i, N, GRID),
                                   atol=1.e-8, rtol=0)
    margin = float(np.minimum(uv, N-1-uv).min())
    if not margin > 0:
        raise TileRejected("target_outside_pair", margin_px=margin)
    return margin


def csv_text(rows):
    if not rows:
        return ""
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
                            lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(v, ".11g") if isinstance(v, float) else v for k, v in row.items()})
    return out.getvalue()


def run(local):
    grid = centres()
    rows, windows, anchor = [], [], None
    radius = float(grid[0]["radius_m"])
    with tiles.open_tiles(local, pids=PLAN["pids"], radius_m=radius) as reader:
        for c in grid:
            key = c["id"]
            if float(c["radius_m"]) != radius:
                raise AssertionError("mixed zero surfaces")
            try:
                pair, images, model, diag = reader.read(float(c["lon_deg"]), float(c["lat_deg"]))
                margin = inspect(pair, images, model, diag)
            except TileRejected as exc:
                rows.append(dict(id=key, status=exc.code, reason=json.dumps(exc.details)))
                print(key, exc, flush=True)
                continue
            if key == "g13":
                anchor = anchor_check(local, pair, images, diag)
            rows.append(dict(id=key, status="ok", n=diag["n_probes"],
                             radius_m=diag["radius_m"], checked_m=diag["validation_radius_m"],
                             min_target_margin_px=margin, min_angle_deg=diag["angle_deg"][0],
                             max_angle_deg=diag["angle_deg"][1], **diag["maxima"]))
            for i, pid in enumerate(model["pids"]):
                src = diag["sources"][pid]
                left, top, right, bottom = src["window_sl"]
                windows.append(dict(id=key, pid=pid, sample=pair.b[i, 0], line=pair.b[i, 1],
                                    left=left, top=top, right_excl=right, bottom_excl=bottom,
                                    n_valid=src["valid_dn"], support_m=src["support_m"],
                                    max_px=diag["affine_px_by_view"][i], cycle_px=diag["cycle_px_by_view"][i],
                                    sha256=src["window_sha256"]))
            print(key, "ok", flush=True)

    results = {"geometry.csv": csv_text(rows), "windows.csv": csv_text(windows)}
    deps = [HERE/f for f in ("plan.json", "centres.csv", "freeze.py", "tile_checks.py",
                             "a11_tiles.py", "verify.py")]
    deps += [tiles.ORBIT/f for f in ("pushbroom.py", "scenes.csv", "kernels.csv")]
    deps += [tiles.IMAGERY/f for f in ("manifest.csv", "nac.py", "fetch_nac.py")]
    deps += [tiles.BASE/"affine_a11"/f for f in ("camera.py", "build.py", "coefficients.json")]
    deps += [tiles.SRC/"lunargs/rectify.py"]
    ok = [r for r in rows if r["status"] == "ok"]
    report = dict(plan=PLAN["id"], requested=len(grid), accepted=len(ok), windows=len(windows),
                  probes=sum(r["n"] for r in ok), anchor=anchor,
                  verified_kernels=len(reader.provenance["kernel_sha256"]),
                  packages=dict(python=platform.python_version(), numpy=np.__version__,
                                scipy=scipy.__version__, spiceypy=spiceypy.__version__,
                                cspice=spiceypy.tkvrsn("TOOLKIT")),
                  sources={p.relative_to(tiles.ROOT).as_posix(): digest(p) for p in deps},
                  results={k: hashlib.sha256(v.encode()).hexdigest() for k, v in results.items()})
    results["verification.json"] = json.dumps(report, ensure_ascii=False, allow_nan=False,
                                               indent=2, sort_keys=True)+"\n"
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, required=True, help="root of orbit and imagery caches")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    args = parser.parse_args()
    for filename, text in run(args.local).items():
        path = HERE/filename
        if args.write:
            path.write_text(text, encoding="utf-8", newline="\n")
        elif text.encode() != path.read_bytes():
            raise SystemExit("replay difference: "+filename)
    print("PASS: frozen replay" if args.check else "Wrote development evidence")
