"""R340 冻结场的 CPU 合成旁证。实测分类永远取封存左视图。"""
import numpy as np

from inputs import ARMS, CX, CY, F, H, W, count, need, peak, unpack


def screen(field):
    x, y, z = field["xyz"].astype(float).T
    q = field["quat"].astype(float)
    w, i, j, k = (q / np.linalg.norm(q, axis=1)[:, None]).T
    rowx = np.stack([1-2*(j*j+k*k), 2*(i*j-w*k), 2*(i*k+w*j)], 1)
    rowy = np.stack([2*(i*j+w*k), 1-2*(k*k+i*i), 2*(j*k-w*i)], 1)
    rowz = np.stack([2*(i*k-w*j), 2*(j*k+w*i), 1-2*(i*i+j*j)], 1)
    u, v = x/z, y/z
    need(np.min(z) > .2 and peak(u) < 1.3*W/(2*F)
         and peak(v) < 1.3*H/(2*F), "linear projection domain")
    scale = field["scale"].astype(float)*(F/z)[:, None]
    p, r = ((row-dir_[:, None]*rowz)*scale for row, dir_ in ((rowx, u), (rowy, v)))
    a, b, c = (np.sum(mat, axis=1) for mat in (p*p, p*r, r*r))
    a += .3
    c += .3
    det = a*c-b*b
    half = (a+c)/2
    radius = np.ceil(3*np.sqrt(half+np.sqrt(np.maximum(.1, half**2-det))))
    order = np.argsort(z, kind="stable")
    return tuple(arr[order] for arr in
                 (F*u+CX, F*v+CY, z, field["alpha"].astype(float), radius,
                  c/det, -b/det, a/det))


def compose(a):
    after = np.cumprod(1.-a, axis=1)
    before = np.ones_like(a)
    before[:, 1:] = after[:, :-1]
    return np.where(after >= 1e-4, before*a, 0.)


def moment(w, z):
    den = w.sum(1)
    return np.divide(w@z, den, out=np.zeros_like(den), where=den > 1e-6)


def block(a, z, ref):
    """按 Z 升序，列为候选，行是同一瓦片的像素。去一侧要重算透射率。"""
    near = z[None, :] < ref[:, None]-1
    far = z[None, :] > ref[:, None]+1
    good = ~near & ~far
    w = compose(a)
    return dict(z=moment(w, z), alpha=w.sum(1), plain=moment(a, z),
                near_removed=moment(compose(a*~near), z),
                far_removed=moment(compose(a*~far), z),
                target=((a > 0) & good).any(1), reached=((w > 0) & good).any(1),
                near_w=(w*near).sum(1), far_w=(w*far).sum(1),
                near_before=1-np.prod(1-a*near, axis=1))


def render(s, field):
    u, v, z, a, r, xx, xy, yy = screen(field)
    x, y = s["u"], s["v"]
    cell = x//16 + 100*(y//16)
    need(np.all((x >= 0) & (x < W) & (y >= 0) & (y < H)), "address")
    out = {}
    for tag in np.unique(cell):
        loc = np.flatnonzero(cell == tag)
        lo, top = tag % 100 * 16, tag//100 * 16
        keep = ((u-r < lo+16) & (u+r >= lo+1) & (v-r < top+16) & (v+r >= top+1))
        du = x[loc, None]-u[keep]
        dv = y[loc, None]-v[keep]
        power = -.5*(xx[keep]*du**2+yy[keep]*dv**2)-xy[keep]*du*dv
        alpha = np.minimum(.99, a[keep]*np.exp(power))
        alpha[alpha < 1/255.] = 0.
        for name, val in block(alpha, z[keep], s["ref"][loc]).items():
            if name not in out:
                out[name] = np.zeros(len(cell), val.dtype)
            out[name][loc] = val
    return out


def summarize(ref, official, origin, d):
    err = d["z"] - ref
    dz, da = np.abs(official.z-d["z"]), np.abs(official.alpha-d["alpha"])
    hit = (d["alpha"] > 0) & (d["z"] > 0)
    agree = ((hit == official.valid)
             & ((hit & (err < -1)) == (official.code == 1))
             & ((hit & (err > 1)) == (official.code == 2)))
    match = agree & (dz <= .001) & (da <= .001)
    check = dict(n=len(ref), disagree=count(~agree), residual_gt_gate=count(~match),
                 max_um=round(1e6*peak(dz), 3), max_alpha=round(peak(da), 9),
                 mean_um=round(1e6*float(dz.mean()), 3))
    check["valid_mismatch"] = count(hit != official.valid)
    check["dz_max_both_mm"] = round(1000*peak(dz[hit & official.valid]), 5)
    data = dict(check=check)
    slices = {"all": np.ones_like(hit), "good_root": ~origin.bad,
              "bad_root": origin.valid & origin.bad, "none": ~origin.valid}
    for part, mask in slices.items():
        sub = {}
        for label, sign in (("near", 1), ("far", 2)):
            raw = mask & (official.code == sign)
            good = raw & match & d["target"]
            cleaned = d[label+"_removed"]
            sub[label] = dict(
                n=count(raw), unmatched=count(raw & ~match), no_target=count(raw & match & ~d["target"]),
                target=count(good), stopped=count(good & ~d["reached"]),
                near_half=count(good & (d["near_before"] >= .5)),
                side_majority=count(good & (2*d[label+"_w"] >= d["alpha"])),
                erase_ok=count(good & (cleaned > 0) & (np.abs(cleaned-ref) <= 1)),
                plain_ok=count(good & (d["plain"] > 0) & (np.abs(d["plain"]-ref) <= 1)))
            rec = sub[label]
            need(rec["unmatched"]+rec["no_target"]+rec["target"] == rec["n"], "mix count")
        data[part] = sub
    return data


def probe(folder, lock, s, fields, states):
    results = {}
    for arm in ARMS:
        out = {}
        for step in ("init", "final"):
            path = arm+"/adaptive/"+step+".npz"
            f = unpack(folder/"run"/path, lock["files"][path], ("xyz", "scale", "quat", "alpha"))
            need(len(f["xyz"]) == len(fields[arm]["key"]) or step == "final", "roots")
            out[step] = summarize(s["ref"], states[arm][step], states[arm]["Z0"], render(s, f))
        results[arm] = out
    return results
