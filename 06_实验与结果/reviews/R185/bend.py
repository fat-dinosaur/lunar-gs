"""From the artificial camera and seed to both held-out scores. No author imports."""
import json
from math import factorial
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import brentq
from scipy.special import roots_legendre

from recount import SRC, BUDGET, GRID, POINTS, check, load, save_or_check

# E037 public A0 constants. All intensities below are analytic or artificial.
OBS = np.array([[.3560958147271338, -.021123786759167026, .9342106595231998],
                [-.37554020546064776, .014266345347897476, .9266962962443461]])
SUN_UP = np.array([.5547651136646867, .5640811691178726])
RAY = OBS[:, :2]/OBS[:, 2, None]
D = RAY[0]-RAY[1]
CENTERS = np.array([[127.73, 127.21], [127.19, 127.66]])
STEP = .625
PHASES = [slice(0, 49), slice(49, 85)]


def bend(n):
    return 1.8*np.cos(n*np.pi/64.+.24)


def quadrature(order):
    u, w = roots_legendre(order)
    rows = []
    for view in range(2):
        north = STEP*(np.arange(256)[:, None]+u/2.-CENTERS[view, 1])
        # Directly solve for equivalent height drift using the observed row.
        if view:
            h = np.array([brentq(lambda z: z-bend(n-D[1]*z), -2., 2., xtol=1.e-14)
                          for n in north.flat]).reshape(north.shape)
        else:
            h = np.zeros_like(north)
        rows.append((north-D[1]*h, -D[0]*h))
    return u/2., w/2., rows


def synthesize(g, quad):
    rng = np.random.Generator(np.random.PCG64(37001+g))
    # Draw order is part of the E037 contract.
    rot, scale, phase = rng.random((3, 12))
    omega = 2.*np.pi/(3.*8.**scale)
    we, wn = np.cos(2.*np.pi*rot)*omega, np.sin(2.*np.pi*rot)*omega
    noise = rng.standard_normal((2, 256, 256))
    level = .5*(g % 5-2)
    nodes, weights, tables = quad
    images = []
    for v, (n, shift) in enumerate(tables):
        # Sine addition: row and column responses factor even under north-only drift.
        east = (CENTERS[v, 0]-np.arange(256))*STEP
        horizontal = np.outer(we, east)
        if len(nodes) == 3:
            atten = np.cos(STEP*np.outer(we, nodes)) @ weights
        else:
            atten = np.sinc(we*STEP/(2.*np.pi))  # exact column box
        angle = (n[..., None]*wn+shift[..., None]*we+
                 (we*RAY[v, 0]+wn*RAY[v, 1])*level+phase*2.*np.pi)
        sinpart = np.tensordot(np.sin(angle), weights, axes=(1, 0))
        cospart = np.tensordot(np.cos(angle), weights, axes=(1, 0))
        wave = ((sinpart*atten) @ np.cos(horizontal)+(cospart*atten) @ np.sin(horizontal))
        radiance = SUN_UP[v]*(1.-.07*v)*(.46+wave/60.) + noise[v]*.00065
        check(radiance > 0., "invalid synthetic readout")
        images.append(radiance)
    return np.array(images)


def build_labels():
    # Build independent coefficient arrays, retaining the published numbering.
    shape = np.arange(225)
    coefficients = np.array([0., -2., 2., -4., 4.])
    a, b = coefficients[shape//45], coefficients[(shape//9) % 5]
    d = np.tile([0., -2., -2., 2., 2., -4., -4., 4., 4.], 25)
    u, v = POINTS.T
    r = u*u+v*v
    basis = np.where((shape % 9 % 2)[:, None] == 1, np.exp(-2*r), (1.-np.minimum(1., r))**2)
    field = np.outer(a, u)+np.outer(b, v)+basis*d[:, None]
    z = (np.rint(8*field)[:, None, :]+np.arange(-80, 81, 4)[None, :, None])/8.
    index = np.arange(9225)
    code = (index//41) % 9
    ids = dict(F=index[:41], T=index[code == 0], G=index[(code == 0) | (code % 2 == 1)],
               P=index[code % 2 == 0])
    check({k: len(v) for k, v in ids.items()} == BUDGET, "family indexing")
    z = z.reshape(-1, len(POINTS))
    check(abs(z) <= 22., "outside height range")
    return z, ids


def detector_coords(view, width, height, points):
    e, n = points.T*(width/2.)
    u, v = CENTERS[view]
    return np.stack((v+(n-height*RAY[view, 1])/STEP, u+(height*RAY[view, 0]-e)/STEP))


def audit_support():
    result = {}
    for view in range(2):
        seen = {}
        for width in (128, 64):
            uv = detector_coords(view, width, np.arange(-176, 177)[:, None]/8., POINTS)
            for phase in (0, 1):
                r, c = uv[:, :, PHASES[phase]]
                addr = np.concatenate([(y(r)*256+x(c)).astype(int).ravel()
                                      for y in (np.ceil, np.floor) for x in (np.ceil, np.floor)])
                seen[width, phase] = set(addr.tolist())
            check(not seen[width, 0] & seen[width, 1], "training/test support overlap")
            result[f"v{view+1}_w{width}"] = dict(distinct=[len(seen[width, j]) for j in (0, 1)],
                                                   margin=float(np.min(np.minimum(uv, 255.-uv))))
        result[f"v{view+1}_combined"] = len(set.union(*seen.values()))
        result[f"v{view+1}_cross_6_7"] = len(seen[128, 1] & seen[64, 0])
    result["native_row_gap_lower_px"] = float((5.-44.*max(abs(RAY[:, 1])))/STEP)
    return result


def sweep(images, xy, ids):
    # Dense image evaluation, no author trace lookup. A single training phase
    # is chosen independently of all scores computed on the other phase.
    f = np.array([map_coordinates(img, p, order=1, mode="constant", cval=np.nan,
                                  prefilter=False) for img, p in zip(images, xy)])
    check(np.isfinite(f), "out of image")
    scores = []
    guard = 1.
    for part, side in zip(PHASES, (7, 6)):
        a = f[:, :, part]
        a = a-a.mean(axis=2, keepdims=True)
        rms = np.linalg.norm(a, axis=2)/side
        guard = min(guard, float(abs(rms-.003).min()))
        valid = np.min(rms, axis=0) >= .003
        normalized = a/(side*rms[:, :, None])
        base = normalized[0].reshape(-1, side, side)
        test = normalized[1].reshape(-1, side, side)
        values = []
        for start in (test, np.flip(test, axis=2)):
            other = start
            for _ in range(4):
                score = np.sum(base*other, axis=(1, 2))
                values.append(np.where(valid, score, -np.inf))
                other = np.swapaxes(other, 1, 2)[:, ::-1, :]
        scores.append(np.array(values))
    scores = np.array(scores)
    out = {}
    for fam, which in ids.items():
        val = scores[:, :, which]
        n = np.sum(np.isfinite(val), axis=-1)
        check(n >= 2, "expected at least two choices in flat-bend layer")
        idx = np.argmax(val, axis=2)
        winner = which[idx]
        train = np.take_along_axis(val, idx[:, :, None], axis=2)[..., 0]
        second = np.partition(val, -2, axis=2)[:, :, -2]
        verify = np.take_along_axis(val[::-1], idx[:, :, None], axis=2)[..., 0]
        out[fam] = dict(train=train, verify=verify, ids=winner, n=n,
                        ties=np.sum(val == train[:, :, None], axis=2), margin=train-second)
    return out, guard


def summarize(t, z):
    ids = t["ids"][:, 0]
    delta = np.max(abs(z[ids[0]]-z[ids[1]]))
    witness = bool(delta <= 4 and min(t["train"][:, 0]) >= .96 and min(t["verify"][:, 0]) >= .96)
    return dict(ids=ids.tolist(), train=t["train"][:, 0].tolist(), verify=t["verify"][:, 0].tolist(),
                count=t["n"][:, 0].tolist(), ties=t["ties"][:, 0].tolist(),
                wrong=np.min(t["verify"][:, 1:], axis=0).tolist(),
                s=float(np.min(t["verify"][:, 0])), witness=witness, gap_m=float(delta),
                peak_margin=float(np.min(t["margin"][:, 0])))


def controls():
    # The affine target is analytic. Recalculate recorded solutions without relying
    # on the numerically unstable order of heights tied in exact arithmetic.
    src = json.loads((SRC/"checks.json").read_text(encoding="ascii"))["controls"]
    result = {}
    for width in (128, 64):
        tab = src[str(width)]
        def corr(h, slope, part):
            xy = POINTS[part]*(width/2.)
            z = h+np.rint(8.*POINTS[part, 1]*slope)/8.
            obs = []
            for t in RAY:
                inv = np.linalg.inv(np.eye(2)-np.outer(t, [0., 1./16.]))
                hit = (xy-z[:, None]*t) @ inv.T
                obs.append(hit @ [1., .75])
            return np.corrcoef(obs)[0, 1]
        for name, b in [("flat_h0", 0.), ("tilt_h0", 4.)]:
            check(abs(np.array([corr(0., b, part) for part in PHASES])-tab[name]) < 1.e-12,
                  "affine control")
        for model, picks in tab["selected"].items():
            for j, item in enumerate(picks):
                h, a, b, d, kind = item["params"]
                check(a == d == 0 and kind == "-", "unexpected affine solution")
                check(abs(corr(h, b, PHASES[j])-item["train"]) < 1.e-12, "control training")
                check(abs(corr(h, b, PHASES[1-j])-item["verify"]) < 1.e-12, "control test")
            if model == "T":
                result[str(width)] = dict(tilt_errors_m=[float(np.std(GRID[:, 1]*r["params"][2]))
                                                         for r in picks],
                                          h_gap_m=abs(picks[0]["params"][0]-picks[1]["params"][0]))
    return result


def run():
    z, ids = build_labels()
    xy = [detector_coords(v, 64., z, POINTS) for v in (0, 1)]
    quads = [quadrature(k) for k in (3, 8)]
    results = []
    differences = []
    raw_delta = score_delta = table_delta = 0.
    rms_gap = peak_gap = 1.
    changed = []
    for g in range(15):
        images = [synthesize(g, s) for s in quads]
        raw_delta = max(raw_delta, float(abs(images[1]-images[0]).max()))
        base, guard0 = sweep(images[0], xy, ids)
        fine, guard1 = sweep(images[1], xy, ids)
        rms_gap = min(rms_gap, guard1)
        summary = {k: summarize(v, z) for k, v in base.items()}
        gains = np.min(base["G"]["verify"], axis=0)-np.min(base["T"]["verify"], axis=0)
        differences.append(gains)
        results.append(dict(g=g, families=summary, gains=gains.tolist(),
                            wins_all=bool(gains[0] > max(gains[1:]))))
        for k, spec in base.items():
            if not np.array_equal(spec["ids"], fine[k]["ids"]):
                changed.append([g, k])
            peak_gap = min(peak_gap, float(np.min(fine[k]["margin"])))
            for field in ("train", "verify"):
                score_delta = max(score_delta, float(abs(spec[field]-fine[k][field]).max()))
    # Compare only after every fresh image and decision has been computed.
    table = {(int(r["g"]), r["family"]): r for r in load("predictions.csv")
             if r["terrain"] == "flat" and r["condition"] == "bend" and r["width"] == "64"}
    check(len(table) == 60, "fixed layer")
    for case in results:
        for fam, result in case["families"].items():
            src = table[case["g"], fam]
            for i, side in enumerate("76"):
                check(int(src["id"+side]) == result["ids"][i], "original ID")
                for field in ("count", "ties"):
                    check(int(src[field+side]) == result[field][i], "eligibility or tie drift")
                for field in ("train", "verify"):
                    table_delta = max(table_delta, abs(float(src[field+side])-result[field][i]))
            table_delta = max(table_delta, max(abs(x-float(src[f'wrong{j}']))
                                                 for j, x in enumerate(result['wrong'], 1)))
        g, gt = case["g"], np.array(case["gains"])
        wrong = [float(table[g, "G"]["wrong"+str(i)])-float(table[g, "T"]["wrong"+str(i)])
                 for i in range(1, 8)]
        table_delta = max(table_delta, float(abs(gt[1:]-wrong).max()))
    check(table_delta < 2.e-10, "different prediction scores")
    change = np.array(differences)
    bound = .2*8100.*(.625/4.)**16*(factorial(8)**4)/(17.*factorial(16)**2)
    return dict(support=audit_support(), controls=controls(), peak_gap=peak_gap, rms_gap=rms_gap,
                arithmetic_quadrature_bound=bound, table_discrepancy=table_delta,
                raw_3x3_vs_8=raw_delta, scores_3x3_vs_8=score_delta, changed=changed,
                gt_mean=change.mean(axis=0).tolist(),
                gt_mean_max_wrong=float(change[:, 1:].max(axis=1).mean()),
                wins_all=sum(x["wins_all"] for x in results),
                center_wrong_px_min=float(np.linalg.norm(D)*(.7/STEP)), cases=results)


if __name__ == "__main__":
    save_or_check("bend.json", run())
