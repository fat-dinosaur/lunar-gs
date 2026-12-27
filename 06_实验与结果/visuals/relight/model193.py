"""R193 figure data. Only pinned equations and public geometry, no image input."""
from decimal import Decimal as D
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1]
ROOT = RESULTS.parent
SOURCE = RESULTS / "reviews/R193"
VECTORS = ROOT / "04_月球数据/ratio_geometry/vectors.json"
LOCK = {
    "PLAN.md": "50f7e4391ad9390094a47e219115e31963835641beb5b7c20ebbe453efe9ba33",
    "PROOF.md": "218160d0e49f871602a35c9240a793c8b4cd1545ce3b41c5ad4e80a0f54ab68c",
    "bounds.py": "7dd9eaf86e4ba712389259073823eec07d8c48ff411ca9bf0a517b0e539b9379",
    "bounds.json": "2cafda7beb1fe625bc551d1217882372469035bb66a48978c7920ce844b4f8b9",
    "vectors.json": "00fbbdd41248c57a43b0b7d43fcf2a88b9dfa6558865ae0d7df93a1e080e3c44",
}
EPS, THRESHOLD = D(".01"), D(".054")
HALF_WIDTH, RADIUS = 32., .5


def require(ok, label):
    if not ok:
        raise ValueError(label)


def lf(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


def certificate():
    for name, digest in LOCK.items():
        path = VECTORS if name == VECTORS.name else SOURCE / name
        require(sha256(lf(path)).hexdigest() == digest, name)
    lib = runpy.run_path(str(SOURCE / "bounds.py"))
    cert = lib["certificate"]()
    require(cert == json.loads(lf(SOURCE / "bounds.json")), "R193 certificate differs")
    # Repeat the 256 directed interval calculations, retaining each one's cap for the plot.
    s, v, _, _ = lib["central"]()
    cap = lib["decay"](lib["I"](".5")) / 16
    envelope = []
    for p, q in lib["slope_boxes"](256, cap):
        x = (s[0]*p).absmax()
        j = (s[2]-s[1]*q).lo()
        e = (v[2]-v[0]*p-v[1]*q).hi()
        limit = ((j+x)*(j+e-x)/((j-x)*(j+e+x))).log()
        envelope.append([*q.fmt(), limit.fmt()[1]])
    upper = max(D(r[2]) for r in envelope)
    require(upper == D(cert["mirror_LS_upper"]["256"][1]), "interval maximum")
    require(upper < D(".037421") and upper/4 < D(".009356") < EPS, "mirror bound")
    lo, hi = map(D, cert["two_point_contrast"]["new"]["mixture"])
    require(D(".108853") < lo < hi < D(".209267"), "rounded mixture enclosure")
    require(4*EPS < THRESHOLD < D(".068853") < lo-4*EPS and hi+4*EPS < D(".249267"),
            "classification gap")
    return cert, envelope


def unit(x):
    return x/np.linalg.norm(x)


def geometry(cert):
    central, = [r["views"][0] for r in json.loads(lf(VECTORS)) if r["k"] == 0]
    s, v = (unit(np.array(central[k])) for k in ("s", "v"))
    n = unit(np.array([0., 63., -77.]))
    d = n @ s
    t = [-.75, 0., 0.] + d*n + np.sqrt(7/16-d*d)*np.array([0., -n[2], n[1]])
    g = dict(s=s, m=s*[-1, 1, 1], t=t, v=v)
    require(abs(t @ n-d) < 1e-14 and t[2] > 0 and s[0] > 0 > t[0], "light convention")
    for k, b in (("s", "original_sun"), ("t", "second_sun")):
        for c, (lo, hi) in zip(g[k], cert[b], strict=True):
            require(float(lo) <= c <= float(hi), "light interval")
    for vec in g.values():
        require(abs(np.linalg.norm(vec)-1) < 1e-14 and vec[2] > .038, "view or shadow")
    a = v[:2]/v[2]
    require(.5 + 2*np.linalg.norm(a) < 1.32, "patch")
    j = np.array(central["J"])[:, :2]
    uv = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])/2
    corners = np.linalg.solve(j, uv.T).T
    r = np.linalg.norm(corners, axis=1).max()
    require(float(cert["max_box"][0]) <= r <= float(cert["max_box"][1]) < RADIUS,
            "detector footprint")
    return g, corners


def surface(x, sign=1):
    """World coordinates (..., east/north); metres. No display exaggeration here."""
    return 2*sign*np.exp(-np.sum(x*x, axis=-1)/2048)


def slopes(x, sign=1):
    return -surface(x, sign)[..., None]*x/1024


def intersect(u, v, sign=1):
    a = v[:2]/v[2]
    x = u
    for _ in range(10):
        x = u + surface(x, sign)[..., None]*a
    require(np.max(abs(x-u-surface(x, sign)[..., None]*a)) < 2e-13, "ray inversion")
    return x


def response(p, g, lamp):
    """Pure LS log(f_2/f_1) minus the flat log ratio. No albedo is sampled."""
    v = g["v"]
    e = v[2]-p @ v[:2]

    def norm(l):
        i = l[2]-p @ l[:2]
        return (i/(i+e)) / (l[2]/(l[2]+v[2]))
    return np.log(norm(g[lamp])/norm(g["s"]))


def central_examples(g, cert):
    u = np.array([[-HALF_WIDTH, 0.], [HALF_WIDTH, 0.]])
    examples = {}
    for sign, name in ((1, "mound"), (0, "flat"), (-1, "pit")):
        x = intersect(u, g["v"], sign)
        z, p = surface(x, sign), slopes(x, sign)
        if sign:
            require(p[0, 0]*sign > 0 > p[1, 0]*sign and abs(p[:, 1]).max() < .001629,
                    "west/east slopes")
        info = dict(ENU_m=np.column_stack([x, z]).tolist(), gradient=p.tolist())
        for key, case in (("m", "mirror"), ("t", "new")):
            q = response(p, g, key)
            # Independent formula via unit normal dotted into all three directions.
            n = np.column_stack([-p, np.ones(2)])
            n = n/np.linalg.norm(n, axis=1)[:, None]
            def ls(l, normal):
                return (normal @ l)/(normal @ (l+g["v"]))
            raw = np.log(ls(g[key], n)/ls(g["s"], n))
            normal = np.array([0., 0., 1.])
            flat = np.log(ls(g[key], normal)/ls(g["s"], normal))
            require(np.max(abs(raw-flat-q)) < 2e-15, "normalised ratio")
            c = q[0]-q[1]
            lo, hi = map(float, cert["two_point_contrast"][case]["LS"])
            require(lo < c*sign < hi if sign else c == 0., "centre-ray contrast")
            info[key] = dict(raw_log_ratio=raw.tolist(), q=q.tolist(), C0=c,
                             C_with_errors=[c-.04, c+.04])
        examples[name] = info
    for k in ("m", "t"):
        require(abs(examples["mound"][k]["C0"]+examples["pit"][k]["C0"]) < 1e-14,
                "central symmetry")
    return u, examples


def data():
    cert, envelope = certificate()
    g, corners = geometry(cert)
    u, examples = central_examples(g, cert)
    directions = {
        name: dict(ENU=l.tolist(), azimuth_deg=np.degrees(np.arctan2(l[0], l[1])) % 360,
                   elevation_deg=np.degrees(np.arcsin(l[2]))) for name, l in g.items()}
    vals = dict(source_sha256_LF=LOCK, directions=directions, pixel_corners_m=corners.tolist(),
                centres_W_E_m=u.tolist(), support_radius_m=RADIUS,
                pure_LS_point_examples_W_E=examples, per_reading_log_error=float(EPS),
                flat_C=[-.04, .04], classification_limits=[-float(THRESHOLD), float(THRESHOLD)],
                mirror_uniform_abs_q_upper=cert["mirror_LS_upper"]["256"][1],
                mirror_abs_eta_upper=str(D(cert["mirror_LS_upper"]["256"][1])/4),
                new_mixture_mound_C0=cert["two_point_contrast"]["new"]["mixture"],
                new_mixture_mound_C_outward=[.068853, .249267],
                new_mixture_pit_C_outward=[-.249267, -.068853])
    ue = np.arange(-80., 80.25, .5)
    x = intersect(np.column_stack([ue, np.zeros_like(ue)]), g["v"])
    p = slopes(x)
    profile = np.column_stack([ue, x, surface(x), response(p, g, "m"), response(p, g, "t")])
    centre = profile[np.abs(ue) == HALF_WIDTH]
    for j, key in enumerate(("m", "t")):
        require(np.allclose(centre[:, 4+j], examples["mound"][key]["q"], rtol=0, atol=2e-15),
                "profile markers")
    require(np.max(abs(profile[:, 4])) < float(vals["mirror_uniform_abs_q_upper"]), "mirror cut")
    return g, vals, profile, envelope


def tables(vals, profile, envelope):
    import csv
    from io import StringIO

    def table(header, rows):
        stream = StringIO(newline="")
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(rows)
        return stream.getvalue().encode()
    return {
        "source.json": (json.dumps(vals, allow_nan=False, indent=2)+"\n").encode(),
        "profile.csv": table("ray_E_m X_E_m X_N_m z_m q_mirror q_relight", profile),
        "envelope.csv": table("pN_lo pN_hi abs_q_mirror_upper", envelope),
    }


if __name__ == "__main__":
    for filename, raw in tables(*data()[1:]).items():
        require(lf(HERE / filename) == raw, filename)
        print(filename, sha256(raw).hexdigest())
