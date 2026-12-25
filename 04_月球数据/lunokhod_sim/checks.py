"""Public synthetic development scene only. Test geometry and array contracts."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from lunokhod_sim.simulate import CACHE, CFG, HI, LO, Surface, base, check, np, rt
from lunokhod_orbit.sites import geometry


def run(cams, shared):
    spec = CFG["development"]
    surf = Surface(spec)
    folder = CACHE/"dev/1"
    report = json.loads((folder/"checks.json").read_text(encoding="utf8"))
    for stem in ("image", "truth"):
        check(rt.digest(folder/(stem+".npz")) == report[stem+"_sha256"], stem)
    with np.load(folder/"image.npz", allow_pickle=False) as image:
        check(set(image.files) == {"if_image", "pid", "line0", "lon_E", "lat_N"}, "image keys")
        data = image["if_image"]
        lines = image["line0"]
        check(lines.dtype == np.int32 and lines.shape == (2,) and tuple(image["pid"]) == rt.PIDS, "metadata")
        check(image["lon_E"] == surf.lon and image["lat_N"] == surf.lat, "station")
        check(data.shape == (2, 400, 5064) and data.dtype == np.float32, "image")
        check(np.isnan(data[:, :, :LO]).all() and np.isnan(data[:, :, HI:]).all()
              and np.isfinite(data[:, :, LO:HI]).all(), "mask")
    with np.load(folder/"truth.npz", allow_pickle=False) as truth:
        check(set(truth.files) == {"height_m", "spacing_m", "lon_E", "lat_N", "row_bias_px"}, "truth keys")
        z, bias = truth["height_m"], float(truth["row_bias_px"])
        check(z.shape == (129, 129) and z.dtype == np.float64 and np.isfinite(z).all(), "height map")
        check(truth["spacing_m"] == 1.5 and z[64, 64] == spec["base_m"] and bias == spec["bias_px"]
              and truth["lon_E"] == surf.lon and truth["lat_N"] == surf.lat, "truth metadata")
    wide = geometry(shared)
    pair = rt.build(wide, cams, surf.lon, surf.lat)
    axis = np.arange(-64, 65, 4)*1.5
    e, s = np.meshgrid(axis, axis)
    points = pair[0].grid.exact(e, s, z[::4, ::4])
    err, normal, x, y = surf.residual(points)
    check(max(np.max(abs(err)), np.max(abs(x-e)), np.max(abs(y-s))) < 1e-7, "chart closure")
    gradient = np.stack([(surf.residual(points+t)[0]-surf.residual(points-t)[0])/.02
                         for t in .01*np.eye(3)], axis=-1)
    report["gradient_error_max"] = float(np.linalg.norm(gradient-normal, axis=-1).max())
    check(report["gradient_error_max"] < 1e-6, "normal")
    coords = []
    for j, v in enumerate(pair):
        u, l = v.project(v.grid.radial(e, s), z[::4, ::4])
        target = np.array([v.cam.project(p) for p in points.reshape(-1, 3)])
        discrepancy = np.column_stack([u.ravel(), l.ravel()])-target
        worst = float(np.linalg.norm(discrepancy, axis=1).max())
        check(worst < .01, "grid projection")
        report["cameras"][j]["wide_max_error_px"] = worst
        check(round(v.center[1])-200 == lines[j], "incorrect crop")
        coords.append((l-lines[j], u))

    def sample(j, offset=0.):
        l, u = coords[j]
        return base.map_coordinates(data[j], [l+offset, u], order=1, prefilter=False).ravel()

    left = sample(0)
    for key, offset in (("correct", bias), ("opposite", -bias), ("ignored", 0.)):
        report["rho_"+key] = float(np.corrcoef(left, sample(1, offset))[0, 1])
    check(report["rho_correct"] > max(report["rho_opposite"], report["rho_ignored"]), "bias sign")
    report["height_range_m"] = [float(z.min()), float(z.max())]
    report["site"] = spec["site"]
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--shared", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    with rt.pair(args.shared) as cams:
        data = run(cams, args.shared)
    text = json.dumps(data, indent=2, allow_nan=False)+"\n"
    if args.verify:
        check((HERE/"development.json").read_text(encoding="utf8") == text, "development drift")
    else:
        (CACHE/"development.json").write_text(text, encoding="utf8", newline="\n")
    print(text)
