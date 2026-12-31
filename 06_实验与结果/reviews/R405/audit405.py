"""Audit serialized frames and tracks offline. No trainer imports."""
from pathlib import Path
import sys
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from lock405 import (np, BASE, JOBS, EXTRA, ROLES, EYES, RATES, LABELS, DIMS, HERE, PUB,
                     KEYS, CROP, SHAPE, BAND, F, BM, CX, CY, DELTA, memory, material, origin,
                     load, read, save, work, require, digest, view_z)
from audit402 import expect
from judge391 import masks


def tracks(path, mode, start, end, initial_mse, witness):
    """Check every saved frame. Reconstruct only the last increment from moments."""
    t = np.load(path/"states.npy", allow_pickle=False, mmap_mode="r")
    old = start["born"] == 0
    n = len(old)
    require(t.dtype == np.float32 and t.shape == (61, n, 12), "trace size")
    for k, p in ((0, start), (60, end)):
        expect(t[k], np.column_stack([p[key] for key in LABELS]), "trace boundary")
    fixed = mode in ("freeze", "mean", "double", "mix")
    hold = t[0, old] if fixed else None
    for row in t:
        require(np.isfinite(row).all() and (np.abs(row[:, 7:10]) < 30).all()
                and (np.abs(row[:, 10:]) < 20).all()
                and np.max(abs((row[:, 3:7]**2).sum(1)-1)) < 4e-6, "parameter guard")
        u, v, D = row[:, :3].astype(float).T
        ur = u+DELTA-D
        require(((u >= 0) & (u <= 2879) & (v >= 0) & (v <= 431) & (ur >= 0) & (ur <= 2879)
                 & (abs(u-CX) <= .65*2880) & (abs(ur-CX-DELTA) <= .65*2880)
                 & (abs(v-CY) <= .65*432) & (D > F*BM/120.) & (D < F*BM/.21)).all(), "view guard")
        if fixed:
            expect(row[old], hold, "frozen O")
        if mode == "gray":
            expect(row[:, :-1], t[0, :, :-1], "not gray-only")
    log = load(path/"history.npz")
    expect(log["step"], np.arange(1, 61), "iteration")
    diag = log["diagnostics"]
    require(diag.shape == (60, 16) and np.isfinite(diag).all() and (diag[:, :8] >= 0).all(),
            "history")
    mse_gap = float(np.max(abs(diag[0, :2]-initial_mse)))
    require(mse_gap < 1e-6, "initial MSE")
    if mode not in ("mean", "double", "mix"):
        require(not diag[:, 8:].any(), "unexpected penalty")
    if mode != "mix":
        require(not diag[:, [9, 10, 11, 13, 14, 15]].any(), "unexpected second moment")
    if mode == "gray":
        require(not diag[:, [2, 3, 4, 5, 7]].any(), "gray-only gradient")
    negative = diag[:, [10, 14]].sum(0).astype(int).tolist()
    low = diag[:, [11, 15]].min(0).tolist()
    require(negative == witness["negative"] and low == witness["lowest_m2"], "roundoff log")
    adam = load(path/"adam.npz")
    pos = 0
    worst = 0.
    for key, dim, rate in zip(LABELS, DIMS, RATES, strict=True):
        m, v = (adam[key+"_"+s].astype(float) for s in ("exp_avg", "exp_avg_sq"))
        require(adam[key+"_step"].item() == 60 and m.shape == v.shape == (n, dim)
                and np.isfinite(m).all() and np.isfinite(v).all() and (v >= 0).all(), "moment")
        if fixed:
            require(not (m[old].any() or v[old].any()), "frozen Adam")
        if mode == "gray" and key != "c":
            require(not (m.any() or v.any()), "gray Adam")
        current = t[59, :, pos:pos+dim].astype(float)
        after = current-(m/(1-.9**60))*rate/(np.sqrt(v/(1-.999**60))+1e-10)
        if key == "q" and mode != "gray":
            after /= np.linalg.norm(after, axis=1, keepdims=True)
            if fixed:
                after[old] = current[old]
        gap = abs(after-end[key])
        require((gap <= 5e-6+4*np.spacing(abs(end[key]))).all(), "last increment")
        worst = max(worst, float(gap.max()))
        pos += dim
    require(abs(worst-witness["last_step_max"]) < 1e-9, "Adam replay")
    return dict(max_last=worst, start_mse_gap=mse_gap, negative=negative, low_m2=low)


def physical(field, params, ids, old, note):
    n = len(ids)
    require(set(field) == set(KEYS) and n == note["kernels"], "state size")
    for t in (field, params):
        require(all(np.isfinite(a).all() for a in t.values()), "finite")
        expect(t["id"], ids, "slots")
        expect(t["born"], ~old.ravel()[ids], "birth")
        require((t["parent"] == -1).all(), "lineage")
    require((field["scale"] > 0).all() and np.max(abs(np.linalg.norm(
        field["quat"].astype(float), axis=1)-1)) < 2e-6 and note["eigen_m2"][0] > 0, "SPD")
    q = params["q"].astype(float)
    for key, expected in (("quat", q/np.linalg.norm(q, axis=1, keepdims=True)),
                          ("scale", np.exp(params["s"].astype(float))),
                          ("alpha", 1/(1+np.exp(-params["a"].astype(float).ravel()))),
                          ("gray", 1/(1+np.exp(-params["c"].astype(float).ravel())))):
        np.testing.assert_allclose(field[key], expected, atol=4e-7, rtol=2e-6)
    x, y, z = field["xyz"].astype(float).T
    u, v, D = params["p"].astype(float).T
    chart = np.column_stack([F*x/z+CX, F*y/z+CY, F*BM/z])
    err = float(np.max(abs(chart-params["p"])))
    right = float(np.max(abs(F*(x-BM)/z+CX+DELTA-(u+DELTA-D))))
    require(max(err, right, note["projection_px"]) < .002 and
            ((z > .21) & (z < 120) & (u >= 0) & (u <= 2879) & (v >= 0) & (v <= 431)).all(),
            "chart")
    return chart, max(err, right)


def image_check(view, n, photo, use, prior, reported, bound, threshold):
    a, z, g, mass, radius = (view[k] for k in ("alpha", "z", "image", "mass", "radius"))
    require(all(t.shape == BAND and np.isfinite(t).all() for t in (a, z, g))
            and (a >= 0).all() and (a <= 1.00001).all() and (z >= 0).all()
            and np.array_equal(z > 0, a > 1e-6), "view")
    require(mass.shape == radius.shape == (n,) and (mass >= 0).all() and (radius >= 0).all()
            and not ((mass > 0) & (radius == 0)).any(), "mass")
    total = a[use].sum(dtype=float)
    gap = abs(mass.sum(dtype=float)-total)/max(total, 1)
    require(max(gap, bound) <= 1e-5 and max(threshold["max_gray"], threshold["max_alpha"]) < 1e-5
            and threshold["max_z_mm"] < .02 and threshold["common"] > 0
            and threshold["lost"] == threshold["gained"] == 0, "reload bound")
    for k, m in (("fixed", use), ("O", prior), ("H", use & ~prior)):
        r = reported[k]
        diff = g[m].astype(float)-photo[m]
        require(int(m.sum()) == r["n"] and int((z[m] <= 0).sum()) == r["holes"]
                and int((a[m] >= .5).sum()) == r["half"]
                and abs(float(np.mean(diff**2))-r["mse"]) < 1e-8, "view metrics "+k)
    return float(gap)


def flatten(z, ids):
    out = np.full(SHAPE, np.nan)
    out.flat[ids] = z.astype(float)*1000
    return out


def strata(root, base):
    points, x4 = masks(base)
    old = base["old"]
    group = load(root/"group/direct.npz")
    src = group["source"]
    points.update(accept=(src >= 0) & (src < 8), fallback=src == 8)
    for k in ("classic", "plane", "open", "photo", "no_anchor"):
        alt = load(root/k/"direct.npz", ["D"])["D"]
        points["change" if k == "classic" else k+"_delta"] = ~old & (abs(group["D"]-alt) > .5)
    a, b = old[:-1], old[1:]
    y1 = dict(all=np.ones_like(a), OO=a & b, HH=~(a | b), mix=a ^ b, contrast=base["vertical"])
    acc = points["accept"]
    x4["accept"] = acc[:, 4:] | acc[:, :-4]
    y1["accept"] = acc[1:] | acc[:-1]
    require(acc.sum() == 5855 and points["change"].sum() == 2149, "group")
    return points, x4, y1


def motions(f, initial, chart, ids, points, peak, domain):
    z = initial["xyz"].astype(float)[:, 2]
    D, D0 = chart[:, 2], F*BM/z
    change = abs(D-D0)
    gap = abs(peak.flat[ids]-D0)-abs(peak.flat[ids]-D)
    yy, xx = np.divmod(ids, 512)
    offsets = abs(chart[:, :2]-np.column_stack((xx+1184, yy+34)))
    moved = np.any(f["xyz"] != initial["xyz"], axis=1)
    rows = {}
    for k in ("O", "H", "nearH", "farH", "accept", "fallback", "change"):
        mask = points[k].flat[ids]
        row = dict(roots=int(mask.sum()), changed=int(moved[mask].sum()), half=int((change[mask] > .5).sum()),
                   closer=int((gap[mask] > .5).sum()), off_cell=int((offsets[mask].max(1) > .5).sum()))
        if k != "change":
            pub = domain[{"nearH": "near", "farH": "far", "accept": "signed"}.get(k, k)]
            require([row[v] for v in ("roots", "changed", "half", "closer")] ==
                    [pub[v] for v in ("roots", "roots_changed", "moved_half", "closer_half")],
                    "root movement "+k)
        rows[k] = row
    return rows

def keylist():
    return list(ROLES)+[f"b{b}/{m}" for b in (0, 1) for m in JOBS]


def name(key):
    return "z0."+key if "/" not in key else key.replace("/", ".")


def predictions(root, event, full=False):
    event.update(gate="identity")
    identity, source, ready, replay, reports = material(root, full)
    require(identity == read(root/"R405/identity.json"), "audit identity")
    base = root/"R403"
    _, _, inputs, loss, old, layers, _ = source
    gray = inputs["gray8"]
    crop = gray[0][CROP]
    layers["vertical"] = abs(crop[1:].astype(int)-crop[:-1]) >= 40
    domains = strata(base, layers)
    photo = gray.astype("f4")/255.
    prev = read(PUB/"R402/seal.json")
    peak = load(base/"peaks.npz", ["peaks"])["peaks"][:, :, 0]
    old_state = load(base/"old/initial.npz")
    output, raw, stamps, ledger, times = {}, {}, {}, {}, {}
    for key in keylist():
        initial = "/" not in key
        role = key if initial else origin(key.split("/")[1])
        path = base/key
        prefix = "initial" if initial else "final"
        token = name(key)
        event.update(role=key, gate="endpoint")
        if initial:
            note = ready["initial"][role]
            record = reports["initial"][role]
        else:
            finish = read(path/"complete.json")
            note = finish["geometry"]
            record = reports["end"][key]
        direct = load(base/role/"direct.npz")
        ids = np.flatnonzero(np.isfinite(direct["D"]))
        old_here = layers["old"].flat[ids]
        field = load(path/(prefix+".npz"))
        params = load(path/(prefix+"_params.npz"))
        chart, err = physical(field, params, ids, layers["old"], note)
        require(replay["replay"][key]["gap_px"] < .002, "original device check")
        if initial:
            seed = load(path/"seed.npz")
            loc = np.column_stack((ids % 512+1184, ids//512+34, direct["D"].flat[ids]))
            expect(seed["id"], ids, "center ids")
            expect(seed["xyz"][:, 2], direct["z"].flat[ids], "center Z")
            require(np.max(abs(chart-loc)) < .002 and max(note["encoding_px"]) < .002,
                    "actual device chart")
            for k in KEYS:
                expect(field[k][old_here], old_state[k], "common O")
            raw[role] = direct["D"]-DELTA
            raw[role][layers["old"]] = inputs["code16"][layers["old"]]/16.
            output[role] = flatten(seed["xyz"][:, 2], ids)
            cpu = load(root/"R401"/role/"main_left.npz", ["alpha", "z"])
            for gate in ("half", "native"):
                v = view_z(cpu["alpha"][CROP], cpu["z"][CROP], gate)
                require(digest(v) == prev["readouts"][gate][role+".main"]["digest"], "upstream CPU")
                output["cpu."+role+("" if gate == "half" else ".loose")] = v
            require(digest(output[role]) == prev["readouts"]["half"][role]["digest"], "seed source")
            stamps[role] = [digest(params[t]) for t in LABELS]
            del seed, cpu
        start = field if initial else load(base/role/"initial.npz")
        info = dict(max_px=err, move=motions(field, start, chart, ids, domains[0], peak, record["domains"]))
        output["root."+token] = flatten(field["xyz"][:, 2], ids)
        event.update(gate="eyes")
        info["eye_mass"] = []
        info["mse"] = []
        for i, eye in enumerate(EYES):
            v = load(path/(prefix+"_"+eye+".npz"))
            gap = image_check(v, len(ids), photo[i], loss[i], old[i], record["eyes"][i],
                              note["mass_relative"][i], note["reload"][i])
            info["eye_mass"].append(gap)
            info["mse"].append(record["eyes"][i]["fixed"]["mse"])
            if initial:
                stamps[role].extend(digest(v[k]) for k in ("alpha", "image", "z", "radius"))
            if not i:
                for gate, postfix in (("half", ""), ("native", ".loose")):
                    output[token+postfix] = view_z(v["alpha"][CROP], v["z"][CROP], gate)
            del v
        if not initial:
            active = finish["method"]
            if active == "gray":
                for postfix in ("", ".loose"):
                    expect(output[token+postfix], output["z0.group"+postfix], "gray geometry")
            if full:
                event.update(gate="track")
                p0 = load(base/role/"initial_params.npz")
                times[key] = tracks(path, active, p0, params, ledger[role]["mse"],
                                    replay["trajectories"][key])
                del p0
        ledger[key] = info
        del start, direct, field, params
        if full and not initial:
            print("checked", key, flush=True)
        memory()
    eq = {r: next(p for p in ROLES if stamps[p] == stamps[r]) for r in ROLES}
    require(eq == ready["equivalent"], "initial equivalence")
    expect(output["group"], output["pin"], "initial group/pin center")
    require(len(output) == 132, "method count")
    seal = dict(identity=identity, equivalent=eq, fields=len(ledger),
                layers={k: digest(v) for k, v in domains[0].items()},
                mm={k: dict(n=int(np.isfinite(v).sum()), sha256=digest(v)) for k, v in output.items()},
                direct_d={k: digest(v) for k, v in raw.items()})
    return seal, ledger, times, output, raw, domains


def check(root, out, event):
    seal, ledger, times, *_ = predictions(root, event, True)
    save(out/"audit.json", dict(fields=ledger, trajectories=times))
    save(out/"seal.json", seal)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("audit405.py ROOT")
    work(Path(sys.argv[1]), "audit", check)
