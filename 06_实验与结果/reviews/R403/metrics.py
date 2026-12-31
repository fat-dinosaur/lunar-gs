"""R403 无标签作用诊断，固定原槽、固定原生像素、固定首峰，所有未答单列。"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"05_算法代码/ellipsoid_gs"))
import refine82_io as io
from refine82_io import np, need, field, CROP, load, unpack, sha
from scipy.ndimage import distance_transform_edt


def count(x):
    return int(np.count_nonzero(x))


def hit(z):
    return np.isfinite(z) & (z > 0)


def delta(a, b, m):
    old, new = hit(a), hit(b)
    both = m & old & new
    gap = abs(a[both].astype(float)-b[both])*1000.
    return dict(n=count(m), common=len(gap), lost=count(m & old & ~new), gained=count(m & new & ~old),
                mean_mm=float(gap.mean()) if len(gap) else None, max_mm=float(gap.max(initial=0)),
                over_1mm=count(gap > 1.))


def edges(a, b, mask, pair):
    result = {}
    for key, axis, shift in (("u4", 1, 4), ("v1", 0, 1)):
        x, y = (np.s_[:, :-shift], np.s_[:, shift:]) if axis else (np.s_[:-shift, :], np.s_[shift:, :])
        m = mask[x] & mask[y] if pair else mask[x] != mask[y]
        i = m & hit(a[x]) & hit(a[y])
        j = m & hit(b[x]) & hit(b[y])
        r = i & j
        da = a[y][r].astype(float)-a[x][r]
        db = b[y][r].astype(float)-b[x][r]
        gap = abs(da-db)*1000.
        result[key] = dict(n=count(m), common=count(r), lost=count(i & ~j), gained=count(j & ~i),
                           mean_mm=float(gap.mean()) if len(gap) else None,
                           sign_flip=count(da*db < 0), over_1mm=count(gap > 1.))
    return result


def peaks(q, p, m):
    # p 预先按 R401 的照片代价排序；不允许用末态挑一个更近的目标。
    exists = np.isfinite(p)
    n = exists.sum(2)
    valid = hit(q)
    diff = abs(q[:, :, None]-p)
    close = diff <= .5
    mask = m & valid & exists[:, :, 0]
    return dict(no_peak=count(m & (n == 0)), one=count(m & (n == 1)), multiple=count(m & (n >= 2)),
                missing=count(m & ~valid), n_fixed=count(mask), first_close=count(mask & close[:, :, 0]),
                mean_first_px=float(diff[:, :, 0][mask].mean()) if mask.any() else None,
                other_only=count(mask & ~close[:, :, 0] & close[:, :, 1:].any(2)),
                none_close=count(mask & ~close.any(2)), ambiguous=count(mask & (close.sum(2) > 1)))


def measure(env, folder, role, phase):
    k, root, loss, old, gray, orig, p, regions = env
    f = field.read(folder/(phase+".npz"))
    current = io.read_pair(folder, phase)
    initial = io.read_pair(root/role, "initial")
    seeds = field.read(root/role/"initial.npz")
    direct = unpack(root/role/"direct.npz")
    eye = []
    for i, now in enumerate(current):
        rec = {}
        for domain, area in (("O", old[i]), ("H", loss[i] & ~old[i]), ("fixed", loss[i])):
            dz = now["z"]
            diff = now["image"][area].astype(float)-gray[i][area]
            rec[domain] = dict(n=count(area), mse=float(np.mean(diff**2)),
                               holes=count(area & ~hit(dz)), half=count(area & (now["alpha"] >= .5)),
                               initial=delta(initial[i]["z"], dz, area))
            if domain == "O":
                rec[domain]["old"] = delta(orig[i]["z"], dz, area)
        eye.append(rec)
    z, z0, prior = [pair[0]["z"][CROP] for pair in (current, initial, orig)]
    known = regions["O"]
    record = dict(eyes=eye, edges={}, domains={})
    for name, base in (("direct", direct["z"]), ("start", z0), ("old", prior)):
        record["edges"][name] = dict(OO=edges(base, z, known, True))
        if name != "old":
            record["edges"][name].update(HH=edges(base, z, ~known, True), OH=edges(base, z, known, False))
    blend = np.divide(k.fx*k.base, z.astype(float), where=hit(z), out=np.full(z.shape, np.nan))
    D = np.full_like(blend, np.nan)
    D.ravel()[f["id"]] = k.chart(f["xyz"])[:, 2]
    raw = np.full_like(blend, np.nan)
    raw.ravel()[seeds["id"]] = k.chart(seeds["xyz"])[:, 2]
    diff = 1000.*np.linalg.norm(f["xyz"].astype(float)-seeds["xyz"], axis=1)
    for name, mask in regions.items():
        root_mask = mask.ravel()[f["id"]]
        ok = mask & hit(D) & np.isfinite(p[:, :, 0])
        moved = diff[root_mask]
        change = abs(raw[ok]-p[:, :, 0][ok])-abs(D[ok]-p[:, :, 0][ok])
        rec = dict(n=count(mask), roots=count(root_mask), roots_changed=count(moved > 0),
                   mean_shift_mm=float(moved.mean()) if len(moved) else None, max_shift_mm=float(moved.max(initial=0)),
                   moved_half=count(abs(D[mask]-raw[mask]) > .5),
                   answered=count(mask & hit(z)), half=count(mask & (current[0]["alpha"][CROP] >= .5)),
                   start=delta(z0, z, mask), direct=delta(direct["z"], z, mask),
                   closer_half=count(change > .5), farther_half=count(change < -.5))
        if name in ("H", "O", "signed", "fallback"):
            rec.update(center_peaks=peaks(D, p, mask), blend_peaks=peaks(blend, p, mask))
        record["domains"][name] = rec
    mass = np.stack([v["mass"] for v in current], 1)
    record["support"] = {name: count((f["born"] == i) & (mass > 0).all(1))
                         for i, name in enumerate(("O", "H"))}
    return record


def limits(d):
    def val(rec):
        return [rec["eyes"][i]["O"]["old"]["mean_mm"] for i in (0, 1)]+[
            rec["edges"]["old"]["OO"][k]["mean_mm"] for k in ("u4", "v1")]
    jobs = d["end"]
    if not all(jobs.values()):
        return dict(complete=False, passed=False)
    scores = {name: np.array([val(jobs[f"b{b}/{name}"]) for b in range(2)]) for name in io.JOBS}
    trials = {}
    for name in ("freeze", "mean", "double"):
        gap = scores[name].min(0)-scores["mix"].max(0)
        wiggle = np.maximum(np.ptp(scores[name], axis=0), np.ptp(scores["mix"], axis=0))
        trials[name] = dict(gap_mm=gap.tolist(), repeat_mm=wiggle.tolist(),
                            better=bool((gap > wiggle+1.e-6).all()))
    complete = True
    for b in range(2):
        a = jobs[f"b{b}/mix"]
        h = a["domains"]["H"]
        complete &= h["moved_half"] >= .01*h["n"] and h["closer_half"] >= .01*h["n"]
        for i in (0, 1):
            v = a["eyes"][i]
            complete &= v["O"]["old"]["lost"] == 0 and v["O"]["initial"]["lost"] == 0
            complete &= v["H"]["half"] >= .98*d["initial"]["group"]["eyes"][i]["H"]["half"]
        complete &= all(a["edges"]["old"]["OO"][key]["lost"] == 0 for key in ("u4", "v1"))
    return dict(complete=True, protection=trials, activity_and_support=bool(complete),
                passed=bool(complete and all(t["better"] for t in trials.values())))


def run(root, obs):
    doc = load(root/"predictions.json")
    need(sha(root/"predictions.json") == sha(io.HOME/"predictions.json") and
         load(io.HOME/"audit.json")["seal"] == sha(root/"predictions.json"), "not verified")
    k, data = io.camera(root), unpack(root/"native.npz")
    gray = io.photo(obs, k, data["loss"])
    old = io.read_pair(root/"old", "initial")
    p = unpack(root/"peaks.npz")["peaks"]
    O = np.isfinite(data["D"])
    near = distance_transform_edt(~O) <= 4.
    source = unpack(root/"group/direct.npz")["source"]
    regions = dict(O=O, H=~O, near=near & ~O, far=~near & ~O, signed=(source >= 0) & (source < 8),
                   fallback=source == 8)
    env = (k, root, data["loss"], data["old"], gray, old, p, regions)
    summary = dict(seal=sha(root/"predictions.json"), initial={}, end={}, cost={}, repeats={})
    for role in io.ROLES:
        summary["initial"][role] = measure(env, root/role, role, "initial")
    for key, h in doc["runs"].items():
        if h is None:
            summary["end"][key] = None
            continue
        item = load(root/key/"complete.json")
        summary["end"][key] = measure(env, root/key, item["origin"], "final")
        summary["cost"][key] = item["cost"]
    for name in io.JOBS:
        if all(doc["runs"][f"b{b}/{name}"] for b in (0, 1)):
            a, b = [io.read_pair(root/f"b{block}"/name, "final") for block in (0, 1)]
            summary["repeats"][name] = [delta(a[i]["z"], b[i]["z"], data["loss"][i]) for i in (0, 1)]
    summary["gate"] = limits(summary)
    print(summary["gate"])
    io.save(io.HOME/"metrics.json", summary)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
