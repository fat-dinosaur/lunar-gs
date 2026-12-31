"""R410 只读几何和重复诊断。只比较预测，不评精度。"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"05_算法代码/ellipsoid_gs"))
from stable90_run import io, st, field, np, need, load, unpack, sha, HOME, ORDER, masks


def count(x):
    return int(np.count_nonzero(x))


def stats(a):
    return dict(mean=float(a.mean()), median=float(np.median(a)), p95=float(np.quantile(a, .95)),
                maximum=float(a.max()))


def drift(a, b, use):
    x, y = a["z"].astype(float), b["z"].astype(float)
    good, fresh = use & (x > 0), use & (y > 0)
    ok = good & fresh
    d = abs(x[ok]-y[ok])
    answer = dict(n=count(use), common=count(ok), lost=count(good & ~fresh), gained=count(fresh & ~good),
                  abs_mm=stats(d*1000), normalized=float(np.mean(2*d/(x[ok]+y[ok]))),
                  above10=count(d > .01), above100=count(d > .1))
    for name, axis, step in (("u4", 1, 4), ("v1", 0, 1)):
        p, q = (np.s_[:, :-step], np.s_[:, step:]) if axis else (np.s_[:-step, :], np.s_[step:, :])
        m = ok[p] & ok[q]
        gap = (x[q][m]-x[p][m])-(y[q][m]-y[p][m])
        answer[name] = dict(n=count(m), mean_mm=float(abs(gap).mean()*1000), over10=count(abs(gap) > .01))
    return answer


def photo(a, b, mask, gray):
    valid = mask & (b["z"] > 0)
    half = mask & (b["alpha"] >= .5)
    oldhalf = mask & (a["alpha"] >= .5)
    err = b["image"][mask].astype(float)-gray[mask]
    return dict(mse=float(np.mean(err*err)), covered=count(valid), half=count(half),
                old_half=count(oldhalf), retained=count(half & oldhalf),
                positive_mass=count(b["mass"] > 0), drift=drift(a, b, mask))


def diag(k, zero, end, ref, pair, mask, gray, hits):
    r0 = st.radii(k, zero)
    r = st.radii(k, end)
    aligned = st.radii(k, end, zero["quat"])
    far = zero["xyz"][:, 2] > 30.
    angles = st.angles(end["quat"], zero["quat"])
    shift = np.linalg.norm(zero["xyz"].astype(float)-end["xyz"], axis=1)
    change = abs(end["scale"].astype(float)/zero["scale"]-1).max(1)
    relative = (r-aligned)/r0
    answer = dict(far=count(far), count=len(shift), shifted=count(shift > 0), center_mm=stats(shift*1000),
                  rotate=count(angles > .1), degrees=stats(angles), long_degrees=stats(angles[far]),
                  reshape=count(change > .01), restricted=count(hits), restricted_steps=int(hits.sum()),
                  rotation_only_max=float(relative.max()), biggest_initial=stats(zero["scale"][far].max(1)))
    eyes = []
    for i in (0, 1):
        a, b = ref[i], pair[i]
        record = photo(a, b, mask[i], gray[i])
        record.update(radius_start=int(a["radius"].max()), radius=int(b["radius"].max()),
                      far_radius_start=stats(a["radius"][far]), far_radius=stats(b["radius"][far]),
                      far_std_start=stats(r0[far, i]), far_std=stats(r[far, i]),
                      far_std_aligned=stats(aligned[far, i]),
                      far_std_ratio=stats(r[far, i]/r0[far, i]),
                      std_ratio=stats(r[:, i]/r0[:, i]))
        eyes.append(record)
    return dict(**answer, eyes=eyes)


def run(root, inputs):
    need(sha(root/"predictions.json") == sha(HOME/"predictions.json"), "seal")
    doc = load(root/"predictions.json")
    need(tuple(doc["order"]) == ORDER, "order")
    k = io.camera(root)
    gray = io.photo(inputs, k, masks(k))
    zero = field.read(root/"initial.npz")
    ref = io.read_pair(root, "initial")
    report = dict(seal=sha(root/"predictions.json"), runs={}, pairs={})
    for method in ("base", "freeze", "limit"):
        reads = []
        states = []
        for b in (0, 1):
            key = f"b{b}_{method}"
            sub = root/key
            reads.append(io.read_pair(sub, "final"))
            end = field.read(sub/"final.npz")
            states.append(end)
            history = unpack(sub/"history.npz")
            info = diag(k, zero, end, ref, reads[b], masks(k), gray, history["hits"])
            info["cost"] = load(sub/"complete.json")
            report["runs"][key] = info
        eyes = [drift(a, b, m) for a, b, m in zip(*reads, masks(k), strict=True)]
        far = zero["xyz"][:, 2] > 30.
        angle = st.angles(states[0]["quat"], states[1]["quat"])
        report["pairs"][method] = dict(eyes=eyes, far_degrees=stats(angle[far]),
            center_mm=stats(np.linalg.norm(states[0]["xyz"].astype(float)-states[1]["xyz"], axis=1)*1000))
        print(method, [(x["abs_mm"]["mean"], x["normalized"]) for x in eyes], flush=True)
    rows = report["runs"]
    gate = {}
    for control, factor in (("base", .5), ("freeze", 1.)):
        per = []
        for i in range(2):
            a, b = [[rows[f"b{j}_{arm}"]["eyes"][i] for j in range(2)] for arm in ("limit", control)]
            flags = dict(drift=report["pairs"]["limit"]["eyes"][i]["normalized"] <
                         factor*report["pairs"][control]["eyes"][i]["normalized"],
                         mse=max(x["mse"] for x in a) <= 1.02*max(x["mse"] for x in b))
            for t in ("covered", "half", "retained"):
                flags[t] = min(x[t] for x in a) >= .99*min(x[t] for x in b)
            per.append(flags)
        gate[control] = per
    live = all(min(x["rotate"], x["reshape"]) >= x["count"]*.1 and x["shifted"] > 0
               for name, x in rows.items() if name.endswith("_limit"))
    report["gate"] = dict(eligible_motion=live, tests=gate,
                          passed={k: live and all(all(eye.values()) for eye in v) for k, v in gate.items()})
    print(report["gate"])
    io.save(HOME/"results.json", report)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
