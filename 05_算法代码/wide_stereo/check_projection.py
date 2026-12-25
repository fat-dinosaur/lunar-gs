"""No pixels. Compare batched row planes with independent per-point SPICE roots."""
import argparse
from collections import Counter
import json
import numpy as np

from geometry import HERE, ROOT, orbit, sites, build


def check_geometry():
    rng = np.random.Generator(np.random.PCG64(170356))
    errors, compared, counts = [], [], Counter()
    angles = np.arange(8)*np.pi/4
    # Interior and edge of the predicted map plus a broad height range.
    with orbit.pair() as cams:
        for row in sites():
            es = np.r_[0., 96*np.cos(angles), rng.uniform(-145, 145, 18)]
            ss = np.r_[0., 96*np.sin(angles), rng.uniform(-145, 145, 18)]
            hs = np.r_[0., np.linspace(-11000., 11000., 8), rng.uniform(-11000., 11000., 18)]
            for v in build(cams, row["lon_E"], row["lat_N"]):
                r = v.grid.radial(es, ss)
                # Test even the inverse projection just outside the scientific columns.
                a = np.column_stack(v.project(r, hs, diagnostics=True))
                x = np.asarray([v.direct(*p) for p in zip(es, ss, hs)])
                d = np.linalg.norm(a-x, axis=1)
                if not np.isfinite(d).all() or d.max() > .01:
                    raise ValueError((row["key"], v.cam.pid, d))
                ok = np.array([v.cam.inside(*p) for p in x])
                uv = np.column_stack(v.project(r, hs))
                if not np.array_equal(np.isfinite(uv).all(axis=1), ok):
                    raise ValueError("classification changed")
                errors.extend(d.tolist())
                counts["inside_science"] += int(ok.sum())
                counts["outside_science"] += int((~ok).sum())
                k = int(np.argmax(d))
                compared.append(dict(key=row["key"], pid=v.cam.pid, error_px=float(d[k]),
                                     east_m=es[k], south_m=ss[k], height_m=hs[k]))
    return dict(locations=len(sites()), seed=170356, n=len(errors), **counts, limit_px=.01,
                median_px=float(np.median(errors)), q99_px=float(np.quantile(errors, .99)),
                worst=max(compared, key=lambda q: q["error_px"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    result = check_geometry()
    if parser.parse_args().verify:
        saved = json.loads((HERE / "projection.json").read_text("utf-8"))
        if any(result[k] != saved[k] for k in ["n", "inside_science", "outside_science"]):
            raise ValueError("counts changed")
        if abs(result["worst"]["error_px"]-saved["worst"]["error_px"]) > 1e-6:
            raise ValueError("projection error drift")
    else:
        dst = ROOT / "local/wide_stereo"
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "projection.json").write_text(
            json.dumps(result, indent=2, allow_nan=False)+"\n", "utf-8", newline="\n")
    print(result)
