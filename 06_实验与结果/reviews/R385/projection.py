"""Rebuild stereo first-order moments and measure official differences without labels."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from material import ALL, FAMILIES, TRAIN, arrays, count, eq, need, save, sealed
from execution import effect


def matrices(state):
    # wxyz, using the outer product and skew form independently of scipy's SVD and rotations.
    q = state["quat"].astype(float)
    q /= np.linalg.norm(q, axis=1)[:, None]
    w, x, y, z = q.T
    skew = np.zeros((len(q), 3, 3))
    skew[:, 0, 1], skew[:, 0, 2], skew[:, 1, 2] = -z, y, -x
    skew = skew-skew.transpose(0, 2, 1)
    rotation = np.eye(3)+2*(w[:,None,None]*skew+skew@skew)
    axes = rotation*state["scale"][:, None, :]
    return axes@axes.transpose(0, 2, 1)


def rays(cam, v, right):
    x, y, z = v["xyz"].astype(float).T
    f, g, b = cam["fx"], cam["fy"], cam["base"]
    u = (x-int(right)*b)*f/z
    t = y*g/z
    m = np.column_stack((u+cam["cx"], t+cam["cy"], b*f/z))
    jac = np.zeros((len(x), 3, 3))
    jac[:,0,0], jac[:,1,1] = f, g
    jac[:,:,2] = -np.column_stack((u,t,b*f/z))
    jac /= z[:, None, None]
    return m, jac@matrices(v)@jac.transpose(0, 2, 1)


def difference(cam, a, b, d):
    result = {}
    for side in (0, 1):
        p, x = rays(cam, a, side)
        q, y = rays(cam, b, side)
        expected = np.column_stack((-side*d, np.zeros_like(d), d))
        err = np.max(abs(q-p-expected))
        rel = np.linalg.norm(y-x,axis=(1,2))/np.linalg.norm(x,axis=(1,2))
        result["LR"[side]] = dict(px=float(err), relative=float(rel.max()))
    return result


def inspect(run, prev, photo):
    doc, _, _ = sealed(run, prev, photo)
    cam = doc["config"]["camera"]
    ref = arrays(run/"base.npz")
    results = {}
    for a in ALL:
        d = arrays(run/"cpu"/a/"decision.npz")["delta"]
        raw = arrays(run/"cpu"/a/"state.npz")
        dist = np.linalg.norm(raw["xyz"].astype(float)-ref["xyz"], axis=1)
        eq(dist > 0, d != 0, "true motion")
        eq((matrices(raw)!=matrices(ref)).any((1,2)), d != 0, "changed shape")
        rc = difference(cam, ref, raw, d)
        need(all(s["px"]<1.e-8 and s["relative"]<=1.e-8 for s in rc.values()), "stereo gate")
        # Report the precision loss at the distinct training encoding, without imposing the
        # double-precision CPU gate on the float32 export.
        reload = arrays(run/a/"init_reload.npz")
        results[a] = dict(moved=count(d), shift_max_mm=float(dist.max()*1000), cpu=rc,
                          reload=difference(cam,ref,reload,d))
    changes = {}
    for f in FAMILIES:
        s, j = f+"_stable", f+"_joint"
        def fields(role):
            return arrays(run/"ready"/(role+".npz"))
        old, new = fields(s), fields(j)
        changed = {key:count((old[key]!=new[key]).reshape(len(old[key]), -1).any(1))
                   for key in old}
        pair = {}
        for label, suffix in zip("LR", ("_view", "_right"), strict=True):
            def read(role):
                return arrays(run/role/("init"+suffix+".npz"), ["z","alpha"])
            pair[label] = effect(read(s), read(j))
        changes[f] = dict(changed=changed, **pair)
    return dict(roles=results, joint_vs_stable=changes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("run", "previous", "photo"):
        p.add_argument(k, type=Path)
    p.add_argument("--save", action="store_true")
    a = p.parse_args()
    save(inspect(a.run, a.previous, a.photo), "projection.json", a.save)
    # Quantify rounding of saturated raw log axes. Only at the fixed end, never clip.
    out = []
    for name in (a.run/("b"+str(i)+"_"+role) for i in range(8) for role in TRAIN):
        raw = arrays(name/"end.npz", ["s"])["s"]
        for stage in ("final", "final_reload"):
            physical = arrays(name/(stage+".npz"), ["scale"])["scale"].astype(float)
            s = np.log(physical)
            violations = (s < -11.) | (s > -1.5)
            need(np.all(raw[violations]==-1.5) and
                 np.all(physical[violations]==np.float32(np.exp(-1.5))), "not rounding")
            out.append(count(violations.any(1)))
    print(len(out), "terminal encodings, saturated rows", min(out), max(out),
          "excess", np.log(float(np.float32(np.exp(-1.5))))+1.5)
