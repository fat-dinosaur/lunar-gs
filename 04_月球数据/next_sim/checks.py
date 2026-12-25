"""Development diagnostics only. No method scores or field products."""
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec
from next_sim.physics import np, map_coordinates
from next_sim.recipes import CFG, require, fingerprint


def wide_module():
    path = Path(__file__).resolve().parents[2]/"05_算法代码/wide_stereo/geometry.py"
    require(fingerprint(path.read_bytes().replace(b"\r\n", b"\n")) ==
            "daf62ba87983e95623e6e32711411f96439f871494599a84ada3dd2d03096963",
            "unexpected wide projection")
    spec = spec_from_file_location("_e014_wide_geometry", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def inspect(surface, image, truth, views):
    spec = CFG["development"]
    checks = CFG["checks"]
    require(set(image) == {"if_image", "pid", "line0", "lon_E", "lat_N"}, "image fields")
    require(set(truth) == {"height_m", "spacing_m", "lon_E", "lat_N", "row_bias_px"}, "truth fields")
    data, lines = image["if_image"], image["line0"]
    require(tuple(image["pid"]) == tuple(CFG["camera"]) and image["pid"].dtype.kind == "U", "camera")
    require(lines.shape == (2,) and lines.dtype == np.int32, "line origins")
    require(data.dtype == np.float32 and list(data.shape) == CFG["images"]["shape"], "strips")
    lo, hi = CFG["images"]["detector_span"]
    require(np.isnan(data[:, :, :lo]).all() and np.isnan(data[:, :, hi:]).all()
            and np.isfinite(data[:, :, lo:hi]).all(), "detector support")
    for item in (image, truth):
        for name, x in (("lon_E",surface.lon), ("lat_N",surface.lat)):
            require(item[name].shape == () and item[name].dtype == np.float64 and item[name] == x, name)
    z, bias = truth["height_m"], float(truth["row_bias_px"])
    require(z.shape == (129,129) and z.dtype == np.float64 and np.isfinite(z).all(), "grid")
    require(z[64,64] == spec["base_m"] and truth["spacing_m"] == 1.5 and bias == spec["bias_px"],
            "development truth metadata")
    axis = np.arange(-64,65,4)*1.5
    e, s = np.meshgrid(axis, axis)
    points = views[0].grid.exact(e, s, z[::4,::4])
    err, normal, x, y = surface.residual(points)
    chart = float(np.max(np.abs([err, x-e, y-s])))
    require(chart < checks["chart_max_m"], "coordinate branch")
    grad = np.stack([(surface.residual(points+t)[0]-surface.residual(points-t)[0])/.02
                     for t in .01*np.eye(3)], axis=-1)
    grad_max = float(np.linalg.norm(grad-normal, axis=-1).max())
    require(grad_max < checks["gradient_max"], "radial gradient")
    wide, coords = [], []
    for j, v in enumerate(views):
        u, l = v.project(v.grid.radial(e,s), z[::4,::4])
        target = np.array([v.cam.project(p) for p in points.reshape(-1,3)])
        diff = np.column_stack([u.ravel(),l.ravel()])-target
        wide.append(float(np.linalg.norm(diff,axis=1).max()))
        require(wide[-1] < checks["wide_max_px"] and round(v.center[1])-200 == lines[j], "projection")
        coords.append((l-lines[j],u))

    def sample(j, offset=0.):
        l, u = coords[j]
        return map_coordinates(data[j], [l+offset,u], order=1, prefilter=False).ravel()

    first = sample(0)
    rho = {key:float(np.corrcoef(first, sample(1,offset))[0,1])
           for key,offset in (("correct",bias),("opposite",-bias),("ignored",0.))}
    require(np.isfinite(list(rho.values())).all() and
            rho["correct"] > max(rho["opposite"],rho["ignored"]), "synthetic bias sign")
    return dict(chart_error_m=chart, gradient_error=grad_max, wide_max_px=wide, rho=rho)
