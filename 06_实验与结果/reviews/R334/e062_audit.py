"""R334/E062. Independent readback and snapshot consistency. No trainer or scan inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import verify_field as vf

MANIFEST = "4f6e3f68e89a042b814905e0b8abb7e2e82e590f409ff316545496d4ff1ab791"
VERIFIER = "8c8f44a6021cf941f54dd9bcd6361ca84c7066f489ebbcd2fc8732e50d61e760"
STATES = ("init", "mid", "final")
EYES = {"left": "_view", "right": "_right"}
NAMES = (*STATES, "change40", "change80", *(s+v for s in STATES for v in EYES.values()))


def digest_inputs(manifest, root, images):
    raw = manifest.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == MANIFEST
    assert hashlib.sha256(Path(vf.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == VERIFIER
    rec = json.loads(raw)
    cam = rec["config"]["camera"]
    for k, target in dict(fx=vf.F, fy=vf.F, base=vf.B, cx=vf.CX, cy=vf.CY,
                          height=vf.H, width=vf.W).items():
        assert abs(cam[k]-target) <= 1e-12, k
    assert vf.sha(images) == rec["config"]["inputs"] == vf.SHA
    hashes = {}
    for name in NAMES:
        path = root/(name+".npz")
        digest = vf.sha(path)
        assert digest == rec["files"]["adaptive/"+path.name], name
        hashes[name] = digest
    return hashes


def read(path, keys):
    with np.load(path, allow_pickle=False) as arrays:
        assert sorted(keys) == sorted(arrays.files)
        return {k: arrays[k] for k in keys}


def unique(a):
    return len(np.unique(a)) == len(a)


def same(a, b):
    return np.array_equal(np.sort(a), np.sort(b))


def locate(data, ids):
    order = np.argsort(data["id"])
    pos = order[np.searchsorted(data["id"][order], ids)]
    assert np.array_equal(data["id"][pos], ids)
    return pos


def change(previous, current, event, step, history):
    old, new = previous["id"], current["id"]
    gone, src, child = (event[k] for k in ("gone", "parent", "children"))
    assert all(a.ndim == 1 and a.dtype.kind in "iu" for a in (gone, src, child))
    assert len(child) == len(src) and unique(child) and unique(gone)
    parents, sizes = np.unique(src, return_counts=True)
    assert (sizes == 2).all() and not np.intersect1d(parents, gone).size
    assert same(np.setdiff1d(old, new), np.r_[parents, gone])
    assert same(np.setdiff1d(new, old), child) and not np.intersect1d(child, history).size
    take = locate(current, child)
    assert (current["born"][take] == step).all() and np.array_equal(current["parent"][take], src)
    shared, a, b = np.intersect1d(old, new, return_indices=True)
    for k in ("parent", "born"):
        assert np.array_equal(previous[k][a], current[k][b])
    assert len(new) == len(old)-len(gone)-len(parents)+len(child)
    by_birth = {}
    for birth in np.unique(previous["born"]):
        ids = old[previous["born"] == birth]
        n, p, k = (int(np.isin(ids, pool).sum()) for pool in (gone, parents, shared))
        assert n+p+k == len(ids)
        by_birth[str(birth)] = dict(before=len(ids), pruned=n, split=p, kept=k)
    return dict(pruned=len(gone), split=len(parents), removed=len(parents)+len(gone),
                born=len(child), kept=len(shared), after=len(new), by_birth=by_birth)


def numbers(x):
    a = np.asarray(x)
    assert np.isfinite(a).all() and a.size
    return dict(n=a.size, median=float(np.median(a)), p95=float(np.quantile(a, .95)), max=float(a.max()))


def pose(data, indices):
    q = data["quat"][indices].astype(float)
    s = data["scale"][indices].astype(float)
    r = Rotation.from_quat(q[:, [1, 2, 3, 0]])
    rot = r.as_matrix()
    cov = (rot*s[:, None, :]**2) @ rot.transpose(0, 2, 1)
    idx = np.argmin(s, axis=1)
    short = rot[np.arange(len(s)), :, idx]
    return s, r, cov, short


def motion(x, y):
    ids, i, j = np.intersect1d(x["id"], y["id"], return_indices=True)
    s, a, p, u = pose(x, i)
    t, b, q, v = pose(y, j)
    # Spectral order is separate from the stored local-axis order.
    earlier, later = (np.sort(w, axis=1) for w in (s, t))
    keep = (earlier[:, 1] >= 1.01*earlier[:, 0]) & (later[:, 1] >= 1.01*later[:, 0])
    inp = abs(np.einsum("ij,ij->i", u, v))
    tilt = np.degrees(np.arccos(np.clip(inp[keep], 0., 1.)))
    fro = lambda m: np.linalg.norm(m, axis=(1, 2))
    xyz = y["xyz"][j].astype(float)-x["xyz"][i].astype(float)
    return dict(
        kept=len(ids), motion_mm=numbers(np.linalg.norm(xyz, axis=1)*1000),
        abs_dz_mm=numbers(abs(xyz[:, 2])*1000),
        rotation_deg=numbers(np.degrees((b*a.inv()).magnitude())),
        shortest_axis_deg=numbers(tilt) if len(tilt) else None,
        abs_axis_change_mm=[numbers(1000*abs(d)) for d in (t-s).T],
        ordered_sd_ratio=[numbers(r) for r in (later/earlier).T],
        cov_relative_fro=numbers(fro(q-p)/fro(p)), cov_change_m2=numbers(fro(q-p)),
        cov_increased_trace=int(np.count_nonzero((t*t-s*s).sum(1) > 0.)),
        abs_alpha=numbers(abs(y["alpha"][j].astype(float)-x["alpha"][i])),
        abs_gray=numbers(abs(y["gray"][j].astype(float)-x["gray"][i])))


def genealogy(root, fields):
    initial, middle, final = (fields[k] for k in STATES)
    assert (initial["born"] == 0).all() and (initial["parent"] == -1).all()
    history = initial["id"]
    result = {}
    family = initial["id"].copy()
    for step, old, new in ((40, initial, middle), (80, middle, final)):
        event = read(root/f"change{step}.npz", ("gone", "parent", "children"))
        result[str(step)] = change(old, new, event, step, history)
        history = np.r_[history, event["children"]]
        previous_id = np.where(new["born"] == step, new["parent"], new["id"])
        family = family[locate(old, previous_id)]
    assert unique(history)
    descendants = np.bincount(locate(initial, family), minlength=len(initial["id"]))
    report = np.bincount(descendants)
    assert sum(i*int(t) for i, t in enumerate(report)) == len(final["id"])
    result["distinct_ids"] = len(history)
    result["families_by_final_size"] = report.tolist()
    result["grandchildren"] = int((middle["born"][locate(middle, final["parent"][final["born"] == 80])] == 40).sum())
    return result


def view_check(record, data, eye):
    img, a, z = (data[k] for k in ("image", "alpha", "z"))
    assert all(x.shape == (vf.H, vf.W) and x.dtype.kind == "f" and np.isfinite(x).all()
               for x in (img, a, z))
    assert (z >= 0).all() and (a >= 0).all() and (a <= 1).all()
    hits = z > 0
    result = dict(missing=int((~hits).sum()), hit=int(hits.sum()), z_positive_m=numbers(z[hits]),
                  image_range=vf.bounds(img), alpha_range=vf.bounds(a),
                  alpha_zero_hit=int((hits & (a == 0)).sum()),
                  z_zero_alpha=int((~hits & (a > 0)).sum()),
                  z_zero_image=int((~hits & (img != 0)).sum()))
    u, v = np.array(vf.PIXELS).T
    result["hit_probes"] = int(hits[v, u].sum())
    for mode in vf.MODES:
        cpu = record[eye][mode]
        dc = abs(np.asarray(cpu["gray"])-img[v, u])
        da = abs(1.-np.asarray(cpu["transmittance"])-a[v, u])
        result[mode] = dict(gray_mae=float(dc.mean()), gray_max=float(dc.max()),
                            alpha_mae=float(da.mean()), alpha_max=float(da.max()))
    return result


def contrast(field, right, ref, cpu):
    """Post-hoc check with direct 2-by-2 inverse and three deliberately wrong blend rules."""
    x, y, z = field["xyz"].astype(float).T
    x = (x-(vf.B if right else 0.))/z
    y = y/z
    j = np.zeros((len(z), 2, 3))
    j[:, 0, 0] = j[:, 1, 1] = 1.
    j[:, 0, 2], j[:, 1, 2] = -x, -y
    _, _, sigma, _ = pose(field, np.arange(len(z)))
    conic = np.linalg.inv((j @ sigma @ j.transpose(0, 2, 1))*(vf.F/z)[:, None, None]**2+.3*np.eye(2))
    front = np.lexsort((field["id"], z))
    probes = []
    for u, v in vf.PIXELS:
        d = np.column_stack([u-vf.CX-vf.F*x, v-vf.CY-vf.F*y])
        power = -.5*np.einsum("ij,ijk,ik->i", d, conic, d)
        a = np.minimum(.99, np.exp(power)*field["alpha"])
        a[a < 1/255.] = 0.

        def comp(order):
            weights = a[order]
            return (weights*field["gray"][order]*np.cumprod(np.r_[1., 1-weights[:-1]])).sum()

        w = float(a.sum())
        probes.append([comp(front), comp(front[::-1]), comp(np.arange(len(z))),
                       float(a @ field["gray"])/w if w else 0.])
    pred = np.array(probes)
    assert np.allclose(pred[:, 0], cpu, rtol=0., atol=1e-11)
    u, v = np.array(vf.PIXELS).T
    return dict(zip(("front", "reversed", "file", "normalized"), np.mean(abs(pred-ref[v, u, None]), 0).tolist()))


def run(manifest, root, images):
    hashes = digest_inputs(manifest, root, images)
    fields, rows, views, control = {}, {}, {}, {}
    for stage in STATES:
        path = root/(stage+".npz")
        rec = vf.check_field(path, initial=(stage == "init"), images=images)
        assert rec["ok"] and rec["sha256"] == hashes[stage], (stage, rec.get("reason"))
        rows[stage] = rec
        f, extras = vf.load_field(path)
        assert extras == 0
        fields[stage] = f
        views[stage] = {}
        for eye, suffix in EYES.items():
            out = read(root/(stage+suffix+".npz"), ("image", "alpha", "z"))
            views[stage][eye] = view_check(rec, out, eye)
            if stage == "final":
                control[eye] = contrast(f, eye == "right", out["image"], rec[eye][vf.MODES[1]]["gray"])
    events = genealogy(root, fields)
    movements = {a+"_"+b: motion(fields[a], fields[b]) for a, b in
                 (("init", "mid"), ("mid", "final"), ("init", "final"))}
    assert hashes == digest_inputs(manifest, root, images)
    return dict(manifest_sha256=MANIFEST, verifier_lf_sha256=VERIFIER, files_sha256=hashes,
                readback=rows, events=events, retained=movements, views=views, final_probe_controls=control)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("manifest", "root", "images", "output"):
        p.add_argument("--"+k, type=Path, required=True)
    opt = p.parse_args()
    report = run(opt.manifest, opt.root, opt.images)
    with opt.output.open("x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(report, indent=2, sort_keys=True, allow_nan=False)+"\n")
    print("R334 E062 OK", len(report["files_sha256"]), report["events"]["distinct_ids"])
