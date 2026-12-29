"""Independent post-hoc R245 audit. Only frozen development inputs. No optimizations (-O)."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
from scipy.ndimage import label

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REC = HERE.parents[1] / "records"
PAIRS = [f"{s}_{l}" for s in "ABC" for l in [30, 270]]
BASES = ("raw", "T", "N", "M", "G")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(n):
    with (REC / f"E0{n}/trials.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check(path, digest):
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == digest, path.name
    return path


def read(path, digest, *names):
    with np.load(check(path, digest), allow_pickle=False) as f:
        return [f[k] for k in names]


def n(a):
    return int(np.count_nonzero(a))


def dist(a):
    return np.percentile(a, [0, 50, 95, 100]).tolist() if a.size else []


def close(x, y):
    assert abs(float(x) - float(y)) < 1e-10, (x, y)


def simulation(lab):
    summary = load(REC / "E050/summary.json")
    cases = [(0, -.6), (0, 0), (0, .6), (1.2, .6), (1.2, 1.2), (1.2, 1.8)]
    y, x = np.mgrid[8:88, 40:120].reshape(2, -1)
    rho = np.hypot(y-47.5, x-79.5) / 16
    inner, outer = rho <= 1, rho > 1.35
    core, rim = rho <= .25, (rho >= 1.1) & ~outer
    kernel = np.maximum(1 - rho**2, 0)**2
    assert n(inner) == 812 and n(core) == 52 and n(rim) == 500
    by_case = {(int(r["seed"]), int(r["case"])): r for r in rows(50) if r["mode"] == "PC7"}
    t = {(int(r["seed"]), int(r["case"])): r for r in rows(47) if r["mode"] == "T"}
    wins, profiles, sizes = 0, [], []
    for seed in range(47001, 47013):
        series = []
        for j, (truth, initial) in enumerate(cases):
            row = by_case[seed, j]
            z0, ref = 30 + kernel * initial, 30 + kernel * truth
            path = lab / "e50/run" / f"{seed}_{j}/PC7.npz"
            d, sx, sy, travel, loss0, loss1, skip, samples = read(
                path, row["state_sha256"], "d", "sx", "sy", "travel", "before", "after", "skip", "samples")
            assert d.shape == (6400,) and (loss1 < loss0).all() and not skip.any()
            np.testing.assert_allclose(abs(d-960/z0)+3*(abs(sx)+abs(sy)), travel, rtol=0, atol=1e-12)
            assert (travel < 1.6-1e-7).all()
            sizes.append(samples.mean())
            z = 960/d
            assert (abs(z-z0) >= 1e-8).all()
            a, r = abs(z-ref), z-ref
            metrics = dict(mae_grid=a.mean(), mae_inside=a[inner].mean(), mae_outer=a[outer].mean(),
                           start_grid=abs(z0-ref).mean(), start_inside=abs(z0-ref)[inner].mean(),
                           center_error=abs(r[core].mean()-r[rim].mean()))
            for field, value in metrics.items():
                close(row[field], value)
            series.append(list(metrics.values()))
        vals = np.array(series)
        good, bias = [1, 4], [0, 2, 3, 5]
        good_grid = vals[good, 0].mean()
        grid, inside, outside, start, start_inside, center = vals[bias].mean(axis=0)
        direction = vals[[2, 5], -1] - vals[[0, 3], -1]
        wins += int(good_grid < np.mean([float(t[seed, j]["mae_grid"]) for j in good])
                    and inside < np.mean([float(t[seed, j]["mae_inside"]) for j in bias]))
        profiles.append([good_grid, grid, inside, outside, start, start_inside, center, *direction])
    fields = "correct bias inside outside bias_start inside_start center D_flat D_pit".split()
    avg = dict(zip(fields, np.mean(profiles, axis=0)))
    for k, v in summary["means"]["PC7"].items():
        close(v, avg[k])
    assert summary["gates"]["PC7"]["wins"] == wins
    challenge = (avg["correct"] <= .012 and avg["inside"] <= .095
                 and max(abs(avg["D_flat"]), abs(avg["D_pit"])) <= .01)
    joint = wins >= 9 and avg["bias"] < avg["bias_start"]
    assert challenge == summary["gates"]["PC7"]["challenge"] and joint == summary["gates"]["PC7"]["joint"]
    return dict(mean_mm={k: v*1000 for k, v in avg.items()}, seeds_winning=wins, challenge=bool(challenge),
                joint=bool(joint), samples=np.mean(sizes), updated=len(sizes)*6400)


def check_fit(x, y, d, left, right, vl, vr):
    """One P-C fit via normalized weighted vectors and linear solve, no reference."""
    i, j = np.mgrid[-3:4, -3:4].reshape(2, -1)
    u, v = x + j, y + i
    b = u - d
    use = vl[v, u].copy()
    lo, hi = np.floor(b-.8).astype(int)-1, np.floor(b+.8).astype(int)+2
    # All audited centers are inside T, and d is in the SGBM search range.
    assert lo.min() >= 0 and hi.max() < vr.shape[1]
    for k in range(len(u)):
        use[k] &= np.all(vr[v[k], lo[k]:hi[k]+1])
    assert n(use) >= 6
    b, u, v, i, j = (w[use] for w in (b, u, v, i, j))
    basis = np.stack([np.ones_like(i), j/3, i/3], axis=1)
    weights = np.exp(-(i*i+j*j)/(2*1.8**2))
    w = np.sqrt(weights/weights.sum())
    subtract_mean = np.eye(len(w)) - np.outer(w, w)
    ref = subtract_mean @ (w * left[v, u])
    assert np.linalg.norm(ref) >= 1e-4
    ref /= np.linalg.norm(ref)
    # Cubic weights (four rows), represented in monomial order.
    coeff = .5*np.array([[0, -1, 2, -1], [2, 0, -5, 3], [0, 1, 4, -3], [0, 0, -1, 1]])

    def objective(p):
        s = b - basis @ p
        k = np.floor(s).astype(int)
        t = s-k
        pix = right[v[:, None], k[:, None]+np.arange(-1, 3)] @ coeff
        val = (pix * np.stack([np.ones_like(t), t, t*t, t**3], 1)).sum(1)
        grad = pix[:, 1] + t*(2*pix[:, 2] + 3*t*pix[:, 3])
        vec = subtract_mean @ (w*val)
        size = np.linalg.norm(vec)
        if size < 1e-4:
            return np.inf, None, None
        vec /= size
        jac = subtract_mean @ ((-w*grad)[:, None]*basis)
        jac = (jac - np.outer(vec, vec @ jac))/size
        return np.sum((vec-ref)**2), jac.T @ jac, jac.T @ (ref-vec)

    p = np.zeros(3)
    loss, hess, g = objective(p)
    assert np.isfinite(loss)
    damping = .02
    for _ in range(10):
        step = np.linalg.solve(hess + np.eye(3)*(1e-12+damping*np.trace(hess)/3), g)
        length = abs(step).sum()
        if length < 1e-8:
            break
        trial = p + step*min(1, .6/length)
        trial /= max(1, abs(trial).sum()/.8)
        obj, h, r = objective(trial)
        if obj < loss:
            loss, hess, g, p = obj, h, r, trial
            damping = max(.4*damping, 1e-6)
        else:
            damping = min(10*damping, 1e8)
    return p, len(w)


def gather(lab, polar, init, key, source, hashes, lock):
    name = key + ".npz"
    refhash = load(REC / "E042/scores.json")[key[0]]["reference_sha256"]
    z, dr, q = read(polar / "eval" / (key[0]+".npz"), refhash, "depth_m", "disparity_px", "q")
    meta = load(REC / "E044/predictions.json")["views"][key]
    left, right, vl, vr, k, b = read(polar / "run/inputs" / name, meta["input_sha256"],
                                     "left", "right", "valid_left", "valid_right", "K", "baseline_m")
    fb = float(k[0, 0])*float(b)
    vl, vr = vl.astype(bool), vr.astype(bool)
    d42, z42 = read(polar / "run/predictions" / name, meta["sgbm_sha256"], "disparity_px", "depth_m")
    d = d42 if source == "sgbm" else read(init / name, meta["prediction_sha256"], "disparity_px")[0]
    assert np.array_equal(np.isfinite(d), np.isfinite(z42))
    h, w = z.shape
    assert (h, w) == (1216, 1936) and np.all(vl[q])
    bands = ((np.arange(h)-96) % 192 < 64) & (np.arange(h) >= 96) & (np.arange(h) < 1120)
    target = q & bands[:, None]
    y, x = np.nonzero(target & np.isfinite(d42))
    group = dict(y=y, x=x, d=d[y, x].astype(float), truth=z[y, x], dr=dr[y, x],
                 d42=d42[y, x].astype(float), z42=z42[y, x].astype(float))
    parts = []
    live_count = 0
    for top in range(80, 1041, 192):
        tag = f"{key}_{source}_{top}"
        block = lab / "e49/run" / tag
        mask, raw, seed, patch = read(block / "init.npz", hashes[tag]["files"]["init.npz"],
                                      "mask", "raw", "start", "patch")
        sl = slice(top, top+96)
        mask = mask.astype(bool)
        assert np.array_equal(mask, vl[sl] & np.isfinite(d[sl]))
        assert np.array_equal(seed, d[sl][mask])
        live = mask & bands[sl, None]
        live_count += n(live)
        keep = target[sl][mask]
        assert raw.dtype == np.float32
        vals = dict(raw=raw[keep].astype(float), T=patch[keep].astype(float), start=seed[keep])
        for m in "NMG":
            f = m+".npz"
            pos, = read(block / f, hashes[tag]["files"][f], "pos")
            vals[m] = pos[keep, 2].astype(float)
        pred, code = read(lab / "e51/run" / tag / "PC.npz", lock[tag]["files"]["PC.npz"], "d", "code")
        assert pred.size == n(live) == lock[tag]["n"] and code.shape == pred.shape
        offset = pred - d[sl][live]
        assert np.isin(code, [0, 1, 2, 4]).all() and (abs(offset) < .800000001).all()
        assert np.all(offset[code % 4 != 0] == 0)
        vals.update(dp=pred[q[sl][live]], code=code[q[sl][live]])
        parts.append(vals)
    group.update({k: np.concatenate([a[k] for a in parts]) for k in parts[0]})
    assert np.array_equal(group["d"], group["start"])
    group["PC"] = np.where(group["dp"] == group["d"], group["raw"], fb/group["dp"])
    # Use full reference neighborhoods before restricting to the scored domain.
    yy = y[:, None] + [-1, 0, 0, 1]
    xx = x[:, None] + [0, -1, 1, 0]
    neighbor = np.where(q[yy, xx], z[yy, xx], np.nan)
    group["jump"] = (abs(neighbor - z[y, x, None]) > .25).any(1)
    group["smooth"] = np.isfinite(neighbor).all(1) & ~group["jump"]
    group["unknown"] = ~(group["jump"] | group["smooth"])
    group["alt"] = (abs(neighbor - group["PC"][:, None]) <= .1).any(1)
    group["alt_start"] = (abs(neighbor - group["raw"][:, None]) <= .1).any(1)
    diagnostics = dict(total_q=n(target), predictions=live_count, scored=len(y))
    return group, diagnostics, fb, (left, right, vl, vr, k, z)


def verify(g, source, key, table):
    ref = g["truth"]
    e0 = abs(g["raw"] - ref)
    masks = dict(all=np.ones(len(ref), bool))
    for prefix, disp, depth in [("", "d42", "z42"), ("start_", "d", "raw")]:
        gross = abs(g[depth]-ref) > 1
        fine = ~gross & (abs(g[disp]-g["dr"]) <= 1)
        masks.update({prefix+"fine": fine, prefix+"mid": ~gross & ~fine, prefix+"gross": gross})
    masks.update({k: g[k] for k in ("jump", "smooth", "unknown")})
    out = {}
    for mode in (*BASES, "PC"):
        e1 = abs(g[mode] - ref)
        assert np.isfinite(e1).all()
        for layer, a in masks.items():
            r = table[source, key, mode, layer]
            assert int(r["n"]) == n(a)
            if not a.any():
                continue
            close(e1[a].mean(), r["mae"])
            for k, c in dict(lt20=e1 <= .02, orig20=e0 <= .02, keep20=(e0 <= .02) & (e1 <= .02),
                             gross=e1 > 1, orig_gross=e0 > 1, remain_gross=(e0 > 1) & (e1 > 1),
                             new_gross=(e0 <= 1) & (e1 > 1)).items():
                assert n(a & c) == int(r[k])
            if mode == "PC":
                assert int(r["skip"]) == n(a & (g["code"] % 4 != 0))
                assert int(r["limit"]) == n(a & (g["code"] == 4))
                assert int(r["stationary"]) == n(a & (g["dp"] == g["d"]))
        out[mode] = dict(all_mm=e1.mean()*1000, fine_mm=e1[masks["fine"]].mean()*1000,
                         own_fine_mm=e1[masks["start_fine"]].mean()*1000,
                         within20=n(e1 <= .02), kept20=n((e0 <= .02) & (e1 <= .02)),
                         gross=n(e1 > 1), new=n((e1 > 1) & (e0 <= 1)), back=n((e1 <= 1) & (e0 > 1)))
    return masks, out


def precision(g, fb, source):
    ref = g["truth"]
    raw, pc = g["raw"], g["PC"]
    def compare(z1, z2):
        a, b = abs(z1-ref), abs(z2-ref)
        return dict(max_um=abs(z1-z2).max()*1e6, flips20=n((a <= .02) != (b <= .02)),
                    net20=n(b <= .02)-n(a <= .02), flips1000=n((a > 1) != (b > 1)),
                    min_margin20_um=abs(a-.02).min()*1e6, min_margin1000_um=abs(a-1).min()*1e6)
    return dict(raw_to_float64=compare(raw, fb/g["d"]), pc_to_float32=compare(pc, pc.astype("f").astype(float)),
                raw_to_E042=compare(raw, g["z42"]) if source == "sgbm" else None)


def reach(g, fb, fine):
    ref, d = g["truth"], g["d"]
    a, b = abs(g["raw"]-ref), abs(g["PC"]-ref)
    t = abs(g["dp"]-d)
    lim = g["code"] == 4
    def envelope(step):
        lo, hi = fb/(d+step), fb/(d-step)
        return np.maximum(np.maximum(lo-ref, ref-hi), 0), np.maximum(abs(lo-ref), abs(hi-ref))
    best, worst = envelope(.8)
    assert (best <= b+1e-5).all() and (b <= worst+1e-5).all()
    # When flagged, true total L1 lies in (.799999, .8] up to machine error.
    hold, _ = envelope(t+1.0001e-6)
    same_abs, _ = envelope(t)
    still = (a > 1) & (b > 1)
    tail = dict(still=n(still), still_improved=n(still & (b < a)),
                still_delta_m=(b-a)[still].sum(), baseline_excess_m=np.maximum(a-1, 0).sum(),
                pc_excess_m=np.maximum(b-1, 0).sum(), original_gross_gain_mm=(a-b)[a > 1].mean()*1000 if (a > 1).any() else None,
                original_nongross_gain_mm=(a-b)[a <= 1].mean()*1000)
    def split(sel):
        miss = sel & (a > 1) & (b > 1) & (best <= 1)
        return dict(n=n(sel), improved=n(sel & (a > b)), worse=n(sel & (a < b)),
                    all_gain_mm=(a-b)[sel].mean()*1000, fine_n=n(sel & fine),
                    fine_gain_mm=(a-b)[sel & fine].mean()*1000,
                    center_px=dist(t[sel]), center_at_0799999=n(sel & (t > .799999)),
                    center_le_04=n(sel & (t <= .4)), may_add=n(sel & (a <= 1) & (worst > 1)),
                    new=n(sel & (a <= 1) & (b > 1)), can_rescue=n(sel & (a > 1) & (best <= 1)),
                    back=n(sel & (a > 1) & (b <= 1)), missed=n(miss), forced=n(sel & (best > 1)),
                    can_rescue_same_abs=n(miss & (same_abs <= 1)), no_rescue_fixed_slopes=n(miss & lim & (hold > 1)), oracle_mm=best[sel].mean()*1000)
    return dict(tail=tail, bound=split(lim), interior=split(~lim), stationary=n(t == 0), skip=n(g["code"] % 4 != 0))



def transfer(polar, k):
    """R233's A to B transfer for three fixed poses, nearest depth per B cell."""
    from scipy.ndimage import minimum_filter
    a, = read(polar / "eval/A.npz", load(REC / "E042/scores.json")["A"]["reference_sha256"], "depth_m")
    poses = load(REC / "E042/poses.json")["B"]
    out = []
    for name in ("30", "270", "pooled"):
        transform = np.array(poses[name]["transform"])
        result = np.full_like(a, np.inf)
        for top in range(0, len(a), 64):
            v, u = np.nonzero(np.isfinite(a[top:top+64]))
            v += top
            points = np.linalg.solve(k, np.vstack([u, v, np.ones(len(v))])) * a[v, u]
            xyz = transform[:3, :3] @ points + transform[:3, 3:4]
            x, y = np.floor((k @ xyz)[:2]/xyz[2]+.5).astype(int)
            ok = (xyz[2] > 0) & (x >= 0) & (x < a.shape[1]) & (y >= 0) & (y < len(a))
            np.minimum.at(result, (y[ok], x[ok]), xyz[2, ok])
        out.append([result, minimum_filter(result, 3)])
    return np.array(out)


def ncc(left, right, x, y, d, dr):
    """R233 strong and contrary photo clues. 1/32 px linear interpolation."""
    delta = np.arange(-4, 5)
    v = y[:, None, None]+delta[None, :, None]
    u = x[:, None, None]+delta[None, None, :]

    def unit(x):
        x = x.reshape(len(y), -1)
        x = x - x.mean(axis=1, keepdims=True)
        size = np.linalg.norm(x, axis=1)
        return x / np.maximum(1e-12, size[:, None]), size/9

    def gray(dn):
        return np.rint(255*np.sqrt(dn.astype("f")/4095)).astype(float)

    a, std = unit(gray(left[v, u]))
    valid = std >= 4
    scores = []
    for disp in (d, dr, d-6, d+6):
        uf = ((x-disp).astype("f")[:, None, None]+delta.astype("f")[None, None, :])
        assert uf.min() >= 0 and uf.max() < right.shape[1]-1
        uf = np.rint(uf*32)/32
        k = np.floor(uf).astype(int)
        frac = uf-k
        c, size = unit((1-frac)*gray(right[v, k])+frac*gray(right[v, k+1]))
        scores.append((a*c).sum(axis=1))
        valid &= size > 0
        if len(scores) == 2:
            usable = valid.copy()
    p, r, minus, plus = scores
    return dict(usable=usable, strong=valid & (p >= .90) & (p-r >= .30) & (p-np.maximum(minus, plus) >= .08),
                contrary=usable & (r >= .90) & (r-p >= .30))


def events(g, imgs, polar, key, cross, fb):
    left, right, vl, vr, _, z = imgs
    a, b = abs(g["raw"]-g["truth"]), abs(g["PC"]-g["truth"])
    use = (a > 1) != (b > 1)
    if not use.any():
        return {}
    x, y, d, dp, dr, raw, pc, ref = (g[k][use] for k in ("x", "y", "d", "dp", "dr", "raw", "PC", "truth"))
    data = dict(x=x, y=y, station=np.full(len(x), key[0]), pair=np.full(len(x), key), a=a[use], b=b[use],
                near=pc < ref, bound=g["code"][use] == 4, t=abs(dp-d))
    data.update({k: g[k][use] for k in ("jump", "smooth", "unknown", "alt", "alt_start")})
    data.update(ncc(left, right, x, y, d, dr))
    other = key[0]+("_270" if key.endswith("_30") else "_30")
    m = load(REC / "E044/predictions.json")["views"][other]
    od, = read(polar / "run/predictions" / (other+".npz"), m["sgbm_sha256"], "disparity_px")
    ol, oright = read(polar / "run/inputs" / (other+".npz"), m["input_sha256"], "left", "right")
    od = od[y, x].astype(float)
    ok = np.isfinite(od)
    same = abs(od-d) <= 1.5
    supported = np.zeros(len(x), bool)
    if ok.any():
        supported[ok] = ncc(ol, oright, x[ok], y[ok], od[ok], dr[ok])["strong"]
    data.update(other_valid=ok, same=same, both_strong=same & data["strong"] & supported)
    for radius in (1, 4, 12):
        close_layer = np.array([np.nanmin(abs(z[i-radius:i+radius+1, j-radius:j+radius+1]-p)) <= .1
                                for i, j, p in zip(y, x, pc)])
        data[f"layer_r{radius}"] = close_layer
    for j, field in enumerate(("A_center", "A_3x3")):
        ret = cross[:, j, y, x] if cross is not None else np.full((3, len(x)), np.inf)
        data[field+"_all_seen"] = np.isfinite(ret).all(0)
        data[field+"_pc"] = (abs(ret-pc) <= .1).all(0)
        data[field+"_ref"] = (abs(ret-ref) <= .1).all(0)
        data[field+"_strong_pc"] = data[field+"_pc"] & data["both_strong"]
    data["central_and_patch"] = data["A_center_pc"] & data["A_3x3_pc"]
    data["central_and_patch_strong"] = data["central_and_patch"] & data["both_strong"]
    data["central_and_patch_ref"] = data["A_center_ref"] & data["A_3x3_ref"]
    data["central_strong_smooth"] = data["A_center_strong_pc"] & data["smooth"]
    data["central_ref_no_jump"] = data["A_center_ref"] & ~data["jump"]
    data["central_ref_large"] = data["A_center_ref"] & (abs(pc-raw) > .02)
    L, R = [np.sqrt(p.astype("f")/4095).astype(float) for p in (left, right)]
    trials = [check_fit(u, v, s, L, R, vl, vr) for u, v, s in zip(x, y, d)]
    p = np.array([q[0] for q in trials])
    data["support"] = np.array([q[1] for q in trials])
    data["fit_err"] = abs(d+p[:, 0]-dp)
    data["slopes"] = abs(p[:, 1:]).sum(1)
    data["flag_diff"] = (abs(p).sum(1) > .799999) != data["bound"]
    # Regression check after the first diagnostic. No exclusion or adjustment on failure.
    assert data["fit_err"].max() < 1e-6 and not data["flag_diff"].any()
    assert np.array_equal(abs(fb/(d+p[:, 0])-ref) > 1, b[use] > 1)
    return data


def event_stats(evt, select):
    a, b = evt["a"][select], evt["b"][select]
    dist0, dist1 = abs(a-1)*1000, abs(b-1)*1000
    stats = dict(n=len(a), margin0_mm=dist(dist0), margin1_mm=dist(dist1),
                 change_mm=dist(abs(a-b)*1000), sum_change_mm=((b-a)*1000).sum(),
                 sum_excess_change_mm=(np.maximum(b-1, 0)-np.maximum(a-1, 0)).sum()*1000,
                 bands={k: dict(both=n((dist0 <= k) & (dist1 <= k)), start_out=n(dist0 > k),
                                end_out=n(dist1 > k), change_gt=n(abs(b-a)*1000 > k))
                        for k in (1, 5, 10, 20, 50)})
    stats.update({k: n(v & select) for k, v in evt.items() if v.dtype == bool})
    stats.update({k: dist(evt[k][select]) for k in ("support", "fit_err", "slopes", "t")})
    stats["unique_cells"] = {}
    for k in ("A_center_pc", "A_center_ref", "A_center_strong_pc", "central_and_patch_strong"):
        idx = select & evt[k]
        stats["unique_cells"][k] = len(set(zip(evt["station"][idx], evt["x"][idx], evt["y"][idx])))
    stats["positions"] = {}
    for site in "ABC":
        idx = select & (evt["station"] == site)
        mask = np.zeros((1216, 1936), bool)
        mask[evt["y"][idx], evt["x"][idx]] = True
        ids, cc = label(mask, structure=np.ones((3, 3)))
        stats["positions"][site] = dict(entries=n(idx), cells=n(mask), components=cc,
                                        largest=int(np.bincount(ids[mask]).max(initial=0)))
    return stats



def combine(pairs, source):
    stats = {}
    for mode in ("PC", *BASES):
        data = [pairs[k]["results"][mode] for k in PAIRS]
        mean = {k: np.mean([p[k] for p in data]) for k in ("all_mm", "fine_mm", "own_fine_mm")}
        counts = {k: sum(p[k] for p in data) for k in ("within20", "kept20", "gross", "new", "back")}
        for scope, size in (("all", "scored"), ("fine", "fine")):
            mean["pooled_"+scope+"_mm"] = np.average([p[scope+"_mm"] for p in data],
                                                      weights=[pairs[k][size] for k in PAIRS])
        stats[mode] = dict(**mean, **counts)
    summary = load(REC / "E051/summary.json")
    pc = stats["PC"]
    wins = {}
    for mode in BASES:
        base = stats[mode]
        gain = np.array([[p["results"][mode][s]-p["results"]["PC"][s] for s in ("all_mm", "fine_mm")]
                         for p in pairs.values()])
        joint = n((gain > 0).all(1))
        passed = joint >= 4 and pc["gross"] <= base["gross"] and (gain.mean(axis=0) > 0).all()
        assert bool(passed) == summary["comparisons"][source]["PC"][mode]["passed"]
        wins[mode] = dict(fine=n(gain[:, 1] > 0), joint=joint, gross_change=pc["gross"]-base["gross"],
                          passed=bool(passed))
    goal = {}
    if source == "sgbm":
        goal = dict(fine=bool(pc["fine_mm"] <= 13.5), at_least_five=wins["raw"]["fine"] >= 5,
                    count20=pc["within20"] > 780845, gross=pc["gross"] <= 60121)
        goal["passed"] = all(goal.values())
        assert goal == summary["goals"]["PC"]
    return dict(stats=stats, comparisons=wins, challenge=goal)


def run(lab, polar, init):
    assert __debug__
    for study in ("E050", "E051"):
        m = load(REC / study / "manifest.json")
        for path, h in m["inputs"].items():
            check(ROOT / path, h)
        for path, h in m["outputs"].items():
            check(REC / study / path, h)
    report = dict(simulation=simulation(lab))
    hashes = load(REC / "E049/predictions.json")["blocks"]
    lock = load(REC / "E051/predictions.json")["records"]
    table = {(r["init"], r["pair"], r["mode"], r["layer"]): r for r in rows(51)+rows(49)
             if r.get("view", "center") == "center"}
    collected, cross = [], None
    for source in ("sgbm", "photo"):
        pairs = {}
        for key in PAIRS:
            g, info, fb, imgs = gather(lab, polar, init, key, source, hashes, lock)
            masks, out = verify(g, source, key, table)
            pairs[key] = dict(**info, fine=n(masks["fine"]), own_fine=n(masks["start_fine"]),
                              results=out, reach=reach(g, fb, masks["fine"]), precision=precision(g, fb, source))
            if source == "sgbm":
                if key == "B_30":
                    cross = transfer(polar, imgs[4])
                event = events(g, imgs, polar, key, cross if key[0] == "B" else None, fb)
                if event:
                    collected.append(event)
            print(source, key, out["PC"]["new"], out["PC"]["back"], flush=True)
        total = {}
        for section in ("bound", "interior", "tail"):
            values = [r["reach"][section] for r in pairs.values()]
            total[section] = {k: sum(m[k] for m in values) for k in values[0]
                              if not k.endswith(("_mm", "_px"))}
        for k in ("total_q", "predictions", "scored", "fine", "own_fine"):
            total[k] = sum(p[k] for p in pairs.values())
        report[source] = dict(pairs=pairs, totals=total, **combine(pairs, source))
    evt = {k: np.concatenate([p[k] for p in collected]) for k in collected[0]}
    report["events"] = {}
    for scope, a in [("all", np.ones(len(evt["a"]), bool)), ("new", evt["b"] > 1), ("back", evt["a"] > 1)]:
        report["events"][scope] = dict(total=event_stats(evt, a),
                                      pairs={p: event_stats(evt, a & (evt["pair"] == p)) for p in PAIRS
                                             if (a & (evt["pair"] == p)).any()})
    return report


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    cli = argparse.ArgumentParser()
    for name in ("lab", "polar", "init"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    doc = run(args.lab, args.polar, args.init)
    text = json.dumps(doc, ensure_ascii=False, indent=1, sort_keys=True, allow_nan=False)+"\n"
    path = HERE / "summary.json"
    if args.write:
        path.write_text(text, encoding="utf-8", newline="\n")
    else:
        assert json.loads(text) == load(path)
        print("R245 verified")
