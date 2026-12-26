"""Offline, development-only, synthetic geometry and radiometry checks."""
import argparse
import json
from pathlib import Path
from simulate import (CACHE, CFG, HERE, HI, LO, Surface, check, map_coordinates, np, rt)


def labels(case, surf, image, truth):
    check(set(image) == {"if_image", "pid", "line0", "lon_E", "lat_N"}, "image fields")
    check(set(truth) == {"height_m", "row_bias_px", "spacing_m", "lon_E", "lat_N"}, "truth fields")
    data = image["if_image"]
    check(tuple(image["pid"]) == rt.PIDS and image["line0"].dtype == np.int32, "pid or lines")
    check(data.shape == tuple(CFG["shape"]) and data.dtype == np.float32, "image dimensions")
    check(np.isnan(data[:, :, :LO]).all() and np.isnan(data[:, :, HI:]).all()
          and np.isfinite(data[:, :, LO:HI]).all(), "invalid column mask")
    for d in image, truth:
        check(d["lon_E"] == surf.lon and d["lat_N"] == surf.lat, "anchor coordinates")
    grid = truth["height_m"]
    check(grid.shape == (97, 97) and grid.dtype == np.float64 and np.isfinite(grid).all()
          and truth["spacing_m"] == 2 and truth["row_bias_px"] == case["bias_px"]
          and grid[48, 48] == case["base_m"], "truth metadata")
    return data, grid


def check_gradient(surf, grid):
    worst = 0.
    for v, u in [(0, 0), (31, 49), (48, 48), (56, 78), (96, 96)]:
        point = rt.world(*surf.coords(2*(u-48), 2*(v-48)), grid[v, u])
        err, normal, x, y = surf.residual(point)
        check(max(abs(err), abs(x-2*(u-48)), abs(y-2*(v-48))) < 1e-7, "wrong chart")
        estimate = np.array([(surf.residual(point+t)[0]-surf.residual(point-t)[0])/.02
                             for t in .01*np.eye(3)])
        worst = max(worst, float(np.linalg.norm(normal-estimate)))
    check(worst < 1e-6, "normal differs from central differences")
    return worst


def inspect(cams, case):
    surf = Surface(case)
    folder = CACHE/"dev"/str(case["i"])
    report = json.loads((folder/"checks.json").read_text())
    for stem in ("image", "truth"):
        check(rt.digest(folder/(stem+".npz")) == report[stem+"_sha256"], stem+" digest")
    with np.load(folder/"image.npz", allow_pickle=False) as image:
        with np.load(folder/"truth.npz", allow_pickle=False) as truth:
            data, grid = labels(case, surf, image, truth)
            starts, bias = image["line0"], float(truth["row_bias_px"])
    report["max_gradient_abs"] = check_gradient(surf, grid)
    xy = np.arange(-96, 97, 8)
    x, y = np.meshgrid(xy, xy)
    test = rt.world(*surf.coords(x, y), grid[::4, ::4]).reshape(-1, 3)
    coords = []
    for j, c in enumerate(cams.values()):
        _, anchor = c.project(rt.world(surf.lon, surf.lat, 0))
        check(round(anchor)-200 == starts[j], "label-dependent strip")
        col, row = np.array([c.project(p) for p in test]).T
        coords.append((row-starts[j], col))

    def lookup(j, offset=0.):
        row, col = coords[j]
        return map_coordinates(data[j], (row+offset, col), order=1, prefilter=False)

    a = lookup(0)

    def rho(o):
        return float(np.corrcoef(a, lookup(1, o))[0, 1])

    report["rho_correct"] = rho(bias)
    report["rho_opposite_sign"] = rho(-bias)
    report["rho_extra_8_rows"] = rho(bias+8)
    check(report["rho_correct"] > report["rho_extra_8_rows"], "8 px offset check")
    if bias != 0:
        check(report["rho_correct"] > report["rho_opposite_sign"], "bias sign check")
    if case["repeat"]:
        # Post-generation diagnostic. Wrong points separated by half/full repeat.
        for dx in (22, 44):
            q = rt.world(*surf.coords(x+dx, y), surf.height(x+dx, y)).reshape(-1, 3)
            col, row = np.array([cams[rt.PIDS[1]].project(p) for p in q]).T
            b = map_coordinates(data[1], (row-starts[1]+bias, col), order=1, prefilter=False)
            report[f"rho_wrong_{dx}m_east"] = float(np.corrcoef(a, b)[0, 1])
    report["radial_range_m"] = [float(grid.min()), float(grid.max())]
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shared", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    with rt.pair(args.shared, CFG["spk"], CFG["clock"]) as cams:
        diagnostics = [inspect(cams, recipe) for recipe in CFG["dev"]]
    txt = json.dumps(diagnostics, indent=2, ensure_ascii=False, allow_nan=False)+"\n"
    if args.verify:
        check(txt == (HERE/"development.json").read_text(encoding="utf8"), "report changed")
    else:
        (CACHE/"development.json").write_text(txt, encoding="utf8", newline="\n")
    for scene in diagnostics:
        print(scene["rho_correct"], scene["rho_extra_8_rows"], scene["rho_opposite_sign"])


if __name__ == "__main__":
    main()
