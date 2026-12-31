"""Manufactured data only. No observation directory is accepted."""
import argparse
from dataclasses import replace
from time import perf_counter
from io import BytesIO
import json
import work82 as w
from work82 import np, need, count, make, api, read


def fixture(case, bad=False):
    large = case == "full"
    if large:
        k = api.Stereo(2880, 432, 4161.221, 4161.221, 1445.077, 216.186, .176252, 1654.136)
        core, lo, hi = w.CORE, -202, 1166
    else:
        k = api.Stereo(144, 72, 100., 100., 71.5, 35.5, .10, 76.75)
        core, lo, hi = (32, 10, 112, 58), -2, 22
    y, x = np.indices((k.height, k.width), dtype=np.int64)
    x0, y0, x1, y1 = core
    cut = np.s_[y0:y1, x0:x1]
    mid = (x0+x1)//2
    rng = np.random.default_rng(401)
    texture = rng.integers(0, 256, size=x.shape, dtype=np.uint8)
    d = -2. if case == "negative" else 6.
    truth = np.full_like(x, d, dtype=float)
    occ = np.zeros_like(x, bool)

    def signal(u, v):
        return np.rint(127.+42.*np.sin(.28*u+.22*v)+39.*np.sin(.71*u-.11*v)
                       +31.*np.cos(.0013*u*v+.059*u)+12.*np.sin(.10*v)).astype(np.uint8)

    if case == "slope":
        slope = .14
        truth += slope*(x-mid)
        left, right = signal(x, y), signal((x+d-slope*mid)/(1.-slope), y)
    elif case in ("step", "full"):
        # Two visible half planes in left view. Near right surface occludes a strip in right.
        near = 210 if large else 14
        truth[x >= mid] = near
        occ = (x >= mid-(near-int(d))) & (x < mid)
        left = texture
        right = texture[y, (x+np.where(x >= mid-near, near, int(d))) % k.width]
    else:
        if case == "period":
            texture = texture[y, x % 8]
        if case == "flat":
            texture.fill(128)
        left, right = texture, np.roll(texture, -int(d), axis=1)
    truth = truth[cut]+k.offset
    O = ((x[cut] % 4) == 0) & (abs(x[cut]-mid) > (36 if large else 7))
    old = np.where(O, truth, np.nan)
    if bad:
        wrong = O & (x[cut] >= mid-16) & (x[cut] < mid) & (y[cut] >= 16) & (y[cut] < 50)
        old[wrong] += 8.
    data = make.Input(k, core, np.stack((left, right)), old, lo, hi)
    data.check()
    return data, truth, occ[cut]


def challenge(data, p, seed):
    def check(state, obj=data):
        f = BytesIO()
        np.savez(f, **state)
        try:
            w.verify_seed(f, obj, p)
        except ValueError:
            return
        raise AssertionError("negative control missed")
    check(seed, replace(data, camera=replace(data.camera, right_cx=data.camera.right_cx+.25,
                                             base=data.camera.base*1.01)))
    for key in ("id", "xyz", "scale", "quat", "born", "gray"):
        a = dict(seed)
        a[key] = a[key].copy()
        if key == "id":
            a[key][0] += 1
        elif key == "born":
            a[key][0] = 2
        elif key == "xyz":
            a[key][0, 1] += .01
        elif key == "scale":
            a[key][0, 1] *= 1.1
        elif key == "quat":
            a[key][0] = [1., 0., 0., 0.]
        else:
            a[key][0] += .0001
        check(a)
    # Cross-bin keys above signed 32 bits must not merge, including a 2**32 separation.
    p64 = np.array([17+2**32, 17, 17], dtype=np.int64)
    s = dict(xyz=np.array([[0., 0., 4.], [0., 0., 3.], [0., 0., 2.]]),
             id=np.array([3, 1, 7], np.int64), gray=np.array([.5, .3, .8]))
    key, gray, mass, z, *_ = read.composite(p64, np.arange(3, dtype=np.int64), np.full(3, .5), s)
    np.testing.assert_array_equal(key, [17, 17+2**32])
    np.testing.assert_allclose([gray, mass, z], [[.475, .25], [.75, .5], [7/3, 4.]])
    return dict(negative_checks=7, collision_free=True)


def scalar(k, state, eye, view):
    """Independent slow products at manufactured integer samples, including an overlap."""
    X = state["xyz"]-[eye*k.base, 0., 0.]
    cov = w.field.covariance(state["quat"], state["scale"])
    uv = X[:, :2]/X[:, 2:]*[k.fx, k.fy]+[k.right_cx if eye else k.cx, k.cy]
    J = np.zeros((len(X), 2, 3))
    J[:, 0, 0], J[:, 1, 1] = k.fx/X[:, 2], k.fy/X[:, 2]
    J[:, :, 2] = -X[:, :2]*[k.fx, k.fy]/X[:, 2:]**2
    Q = np.linalg.inv(J@cov@J.transpose(0, 2, 1)+.30*np.eye(2))
    error = []
    for x in (23, 32, 58, 60, 65, 71, 72, 81, 111, 127):
        for y in (9, 10, 29, 31, 32, 57, 58):
            dxy = [x, y]-uv
            r = np.einsum("ki,kij,kj->k", dxy, Q, dxy)
            t, f, a, z = 1., 0., 0., 0.
            for i in sorted(np.flatnonzero(r <= 9.), key=lambda i: (X[i, 2], state["id"][i])):
                v = state["alpha"][i]*np.exp(-r[i]/2.)
                f += t*v*state["gray"][i]
                a += t*v
                z += t*v*X[i, 2]
                t *= 1.-v
            got = [view[key][y, x] for key in ("image", "alpha", "z")]
            error.append(np.max(abs(np.array(got)-[f, a, z/a if a > 1.e-6 else 0.])))
    need(max(error) < 1e-8, "scalar compositing differs")
    return float(max(error))


def run_case(case):
    data, truth, occ = fixture(case)
    start = perf_counter()
    cells = w.domains(data)
    h = cells["H"]
    arms, counts = w.solve(data)
    _, bank, proposal = arms
    out = dict(holes=count(h), front=count(bank["front"]), gated=count(proposal["group"]["source"][h] < 8),
               occluded_holes=count(h & occ), false_front=count(h & occ & bank["front"]),
               proposed_occluded=count(h & occ & (proposal["group"]["source"] < 8)), arms={})
    if case in ("plane", "period", "flat"):
        other, _, _ = fixture(case, bad=True)
        wrong, _ = w.solve(other)
        for key in ("peaks", "quality", "free", "front", "peak_cost", "peak_quality"):
            need(np.array_equal(bank[key], wrong[1][key], equal_nan=True), "anchor leaked into peaks")
        for key, a in proposal["no_anchor"].items():
            need(np.array_equal(a[h], wrong[2]["no_anchor"][key][h], equal_nan=True), "anchor leaked")
        change = {}
        for role in ("row", "classic", "group", "free", "no_anchor"):
            a, b = (w.direct(d, s, role)["D"] for d, s in ((data, arms), (other, wrong)))
            change[role] = count(abs(a[h]-b[h]) > .5)
        need(change["row"] > 0 and change["free"] == change["no_anchor"] == 0, "contamination")
        via = (proposal["group"]["source"] < 8) & (wrong[2]["group"]["source"] < 8) & h
        impact = abs(proposal["group"]["values"]-wrong[2]["group"]["values"]) > .5
        out["wrong_anchor"] = dict(corrupted=count(abs(other.old-data.old) > 1.), gt_half=change,
                                   shared_gate=count(via), gt_half_shared_gate=count(via & impact))
    if case == "period":
        need(np.array_equal(data.gray[1], np.roll(data.gray[0], -14, axis=1)), "period construction")
    if case == "flat":
        need(out["gated"] == 0 and out["front"] == 0, "flat accepted")
    O_sha = None
    for role in w.ROLES:
        params = w.direct(data, arms, role)
        d = params["D"]
        if role in w.FULL:
            need(np.isfinite(d).all(), "incomplete synthetic field")
        valid = h & np.isfinite(d)
        e = abs(d[valid]-truth[valid])
        out["arms"][role] = dict(new=len(e), gt_half=count(e > .5),
                                 median_abs_px=float(np.median(e)) if len(e) else None)
        if case in ("plane", "negative") and role in ("classic", "free", "group"):
            need(np.median(e) < .1, "wrong sign or phase")
        if case not in ("step", "full"):
            continue
        seed, check = w.build(data, params)
        if O_sha is None:
            O_sha = check["O_array_sha256"]
        need(check["O_array_sha256"] == O_sha, "old kernel changed")
        if role == "group":
            out["audit"] = check
            out["negative"] = challenge(data, params, seed)
        loss, prior = data.masks()
        for eye in (0, 1):
            view, _ = read.render(data.camera, seed, eye, loss[eye])
            if role == "group" and case == "step":
                out["scalar_"+w.SIDE[eye]] = scalar(data.camera, seed, eye, view)
            if role == "pin" and eye == 0:
                out["pin_main"] = w.displacement(data, cells, params, view)["O"]
                alt, _ = read.render(data.camera, seed, eye, loss[eye], variance=.125**2)
                out["pin_narrow"] = w.displacement(data, cells, params, alt)["O"]
                need(out["pin_narrow"]["gt_1um"] == 0, "pin leakage")
            del view
        del seed
    if case == "full":
        out["cost"] = counts["dense"]
        out["compared"] = w.deltas(arms, cells)["classic"]
        need(counts["dense"]["quarter_labels"] == 343, "full sweep")
    out["seconds"] = perf_counter()-start
    out["peak_bytes"] = w.peak()
    need(out["peak_bytes"] < 1.8*2**30, "synthetic memory")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--full", action="store_true")
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    cases = ("plane", "negative", "slope", "period", "flat", "step")
    results = {}
    for case in cases+(("full",) if args.full else ()):
        results[case] = run_case(case)
        print(case, json.dumps({k: v for k, v in results[case].items() if k != "audit"}), flush=True)
    if args.record and args.full:
        w.save_json(w.HERE/"SYNTHETIC.json", results)
