"""QS01. All predeclared artificial cases, no reference data files."""
from inputs import np, qs, cam, kernel, diagnostics, METHODS, ERRORS, HERE, BASE
from checks import run as controls
import json
import itertools
import hashlib
import sys
import time
from collections import Counter, defaultdict


def write(name, obj):
    (HERE/name).write_text(json.dumps(obj, allow_nan=False, sort_keys=True,
                                      ensure_ascii=False, indent=1)+"\n",
                           encoding="utf-8", newline="\n")


def rms(a):
    return float(np.sqrt(np.mean(np.square(a))))


def metrics(pred, ref):
    err = abs(pred-ref)
    nz = abs(ref) > 1.e-10
    return dict(rmse=rms(err), q50=float(np.median(err)), q95=float(np.quantile(err, .95)),
                maximum=float(err.max()), small=int(sum(~nz)), opposite=int(sum(nz & (pred*ref < 0))))


def worst(items):
    result = {}
    for key in items[0]:
        agg = min if key in ("min_weight", "margin") else max
        result[key] = agg(row[key] for row in items)
    return result


class Ledger:
    def __init__(self):
        self.records = defaultdict(lambda: defaultdict(dict))
        self.reasons = Counter()

    def reject(self, m, key, reason):
        k, surface, angle, phase, field, node = key
        # All three field masks for this geometry; the centre is bit four.
        loc = f"{k}.{surface}.{angle}.{phase}"
        values = self.records[m][reason].setdefault(loc, [0, 0, 0])
        values[field] |= 1 << node
        self.reasons[(m, k, reason)] += 1

    def summary(self):
        return [[m, k, r, n] for (m, k, r), n in sorted(self.reasons.items())]


def truth(model, X, h):
    q, dP, J, _ = model.project(X)
    dx = np.linalg.solve(J, -dP)
    return q, dx, np.r_[cam.fixed_target(X, dx, h), cam.fixed_target(X, dx, 0.)]


def stable(k, X, grid, h, dx):
    """Diagnostic cancellation control, with analytic material differences only."""
    b = X@cam.FREQ.T+cam.BIAS
    t = (grid[k.index]-X)@cam.FREQ.T
    delta = (2*np.sin(t*.5)*np.cos(b+t*.5))@cam.AMP
    p = -.5*qs.A*h*h*(cam.FREQ*cam.FREQ).sum(axis=1)
    ref = (cam.AMP*np.sin(b))@np.expm1(p)
    diff = (cam.AMP*np.cos(b)*np.exp(p))@(cam.FREQ@dx)
    return np.array([k.w@delta-ref, k.dw@delta-diff])


def estimate(method, P, dP, q, h, c):
    k = kernel(method, P, dP, q, h)
    return qs.read(k, c), diagnostics(method, k, h, P, dP, q), k


def sweep(methods, exponents, ledger, fine=False, solver=estimate):
    summaries = []
    outer = []
    for e in exponents:
        h = 2.**-e
        grid = cam.lattice(h)
        colors = cam.material(grid)[0]
        nodes = [(4, np.zeros(2), 1.)] if fine else [
            (j, offset, w) for j, (offset, w) in enumerate(cam.area_nodes(h))]
        bins = defaultdict(list)
        for s, ang, v in itertools.product(range(3), repeat=3):
            model = cam.Camera(s, ang, v)
            P, dP = model.project(grid)[:2]
            for p, phase in enumerate(cam.PHASE):
                X = h*np.array(phase)
                q, dx, ref = truth(model, X, h)
                area = defaultdict(list)
                for node, offset, mass in nodes:
                    point = q+offset
                    if node == 4:
                        target = ref
                    else:
                        _, _, y, raw = model.truth(point, h)
                        target = np.r_[y, raw]
                    key = (e, s, ang, p, v, node)
                    for method in methods:
                        try:
                            pred, aux, k = solver(method, P, dP, point, h, colors)
                        except ERRORS as exc:
                            ledger.reject(method, key, str(exc))
                            if "outer ring" in str(exc):
                                wider = cam.lattice(h, n=28)
                                try:
                                    wide, aux, _ = solver(method, *model.project(wider)[:2], point,
                                                          h, cam.material(wider)[0])
                                    outer.append([method, key, wide.tolist(), aux])
                                except ERRORS as err:
                                    outer.append([method, key, str(err)])
                            continue
                        if fine:
                            raw = np.array([k.w@colors[k.index], k.dw@colors[k.index]])
                            row = np.stack([pred-ref[:2], raw-ref[:2], stable(k, X, grid, h, dx)])
                            bins["fine", method].append((row, aux))
                            continue
                        row = np.r_[pred, target]
                        if node == 4:
                            bins["center", method].append((row, aux))
                        area[method].append((mass*row, aux))
                if not fine:
                    for m, rows in area.items():
                        if len(rows) == 9:
                            bins["area", m].append((sum(r for r, _ in rows), worst([d for _, d in rows])))
        for group in (["fine"] if fine else ["center", "area"]):
            for m in methods:
                rows = bins[group, m]
                out = dict(method=m, group=group, exponent=e, failures=216-len(rows))
                if rows:
                    out["diagnostics"] = worst([d for _, d in rows])
                    r = np.array([z for z, _ in rows])
                    if fine:
                        for i, name in enumerate(["centered", "raw", "trig"]):
                            out[name] = [rms(r[:, i, j]) for j in range(2)]
                    else:
                        for j, name in enumerate(["value", "jvp", "sharp_value", "sharp_jvp"]):
                            out[name] = metrics(r[:, j % 2], r[:, j+2])
                summaries.append(out)
                stat = out.get("centered") if fine else [out.get(k, {}).get("rmse") for k in ("value", "jvp")]
                print(e, group, m, out["failures"], stat, flush=True)
    return dict(table=summaries, expanded=outer)


def order(subset, k):
    if any(z["failures"] for z in subset):
        return None
    a, b = subset[0][k]["rmse"], subset[2][k]["rmse"]
    if a == 0 or b == 0:
        return None
    return float(np.log2(a/b)/2)


def rates(table, methods):
    out = {}
    for group, m in itertools.product(("center", "area"), methods):
        rows = [z for z in table if z["group"] == group and z["method"] == m]
        if len(rows) != 5:
            raise ArithmeticError("incomplete grid")
        keys = ("value", "jvp", "sharp_value", "sharp_jvp")
        n = sum(x["failures"] for x in rows)
        rates = {k: order(rows[-3:], k) for k in keys}
        out[group+"/"+m] = dict(failures=n, last_three_if_complete=rates,
                                order_gate=(n == 0 and (rates["value"] or 0.) >= 5.5
                                            and (rates["jvp"] or 0.) >= 4.5))
    return out


def digest(path):
    b = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(b).hexdigest()


def run():
    start = time.monotonic()
    tests = controls()
    ledger = Ledger()
    basic = sweep(METHODS, range(1, 6), ledger)
    basic["rates"] = rates(basic["table"], METHODS)
    fine = sweep(("entropy5", "blend5"), range(6, 14), ledger, fine=True)
    result = dict(grid=basic, fine=fine, tests=tests, node_rejections=ledger.summary(),
                  failures=ledger.records, versions=[sys.version.split()[0], np.__version__],
                  scope="QS01 synthetic only", sha256_lf={path.name: digest(path) for path in
                     [HERE/n for n in ("quintic.py", "checks.py", "inputs.py", "study.py")]+
                     [BASE/n for n in ("moment.py", "camera.py", "grid.md")]})
    print("rates", basic["rates"], "elapsed", time.monotonic()-start)
    return result


if __name__ == "__main__":
    write("grid.json", run())
