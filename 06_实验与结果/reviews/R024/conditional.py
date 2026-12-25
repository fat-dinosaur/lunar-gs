"""Extra consistency check in the artificial tile only. NOT an independent coordinate audit.

Locate candidate disk centres using plane/stereo/prior forecast integrals only.
No labels, no target report, no gs/inverse/joint integrals in the search.
Do not infer rejected coordinates. Keep no inferred coordinate files.
"""
from disc import EPS, R, kernel, margin, value
from locked import STEP, MID, BLIND, committed, json, np, predicted, check

LIMIT = json.loads(committed(BLIND+"/geometry_preflight.json"))["max_abs_axis_m"]


def seeds(origin, tangent, surfaces, target):
    """Coarse scan over the plane isoline. The final check uses exact area moments."""
    t = np.arange(-106., 106.001, .11)
    t = t[np.max(abs(origin+t[:, None]*tangent), axis=1) <= LIMIT+.1]
    q = (np.arange(24)-11.5)/12
    u, v = np.meshgrid(q, q)
    keep = u*u+v*v < 1
    offsets = np.stack([u[keep], v[keep]], axis=-1)*R
    scores = []
    for start in range(0, len(t), 96):
        p = origin+t[start:start+96, None]*tangent
        grid = (p[:, None]+offsets[None])/STEP+MID
        i = np.floor(grid).astype(int)
        x, y = i[..., 0], i[..., 1]
        fx, fy = (grid-i).transpose(2, 0, 1)
        z = (surfaces[:, y, x]*(1-np.maximum(fx, fy))+surfaces[:, y+1, x+1]*np.minimum(fx, fy)
             +surfaces[:, y, x+1]*np.maximum(0, fx-fy)+surfaces[:, y+1, x]*np.maximum(0, fy-fx))
        scores.extend(((z.mean(axis=2).T-target)**2).sum(axis=1))
    used = []
    for j in np.argsort(scores):
        if not np.isfinite(scores[j]) or len(used) >= 20:
            break
        if all(abs(t[j]-old) > .20 for old in used):
            used.append(t[j])
            yield t[j]


def candidate(maps, mask, target):
    # At any supported centre the uniform disk integral of an affine plane equals its point value.
    slope = maps["plane_offset_es"][1:]
    origin = slope*((target[0]-maps["plane"][MID, MID])/(slope@slope))
    tangent = np.array([-slope[1], slope[0]])/np.linalg.norm(slope)
    surfaces = np.stack([maps["stereo"], maps["prior"]])

    def residual(t):
        p = origin+t*tangent
        if np.max(abs(p)) > LIMIT+.25 or margin(mask, *p) <= EPS:
            return None
        co = kernel(*p)
        return np.array([value(z, co) for z in surfaces])-target[1:]

    for t in seeds(origin, tangent, surfaces, target[1:]):
        for _ in range(10):
            r = residual(t)
            if r is None:
                break
            if np.max(abs(r)) < 5.e-11:
                p = origin+t*tangent
                if np.max(abs(p)) <= LIMIT+1.e-6:
                    return p
                break
            u = residual(t+1.e-5)
            if u is None:
                break
            grad = (u-r)/1.e-5
            t -= np.clip((grad@r)/max(float(grad@grad), 1.e-15), -.25, .25)
    return None


def recover(rec, maps, mask):
    tables = [{v["key"]: v["height_m"] for v in rec["nominal"][method]["endpoints"]}
              for method in ("plane", "stereo", "prior")]
    locations = {}
    for key in tables[0]:
        triple = [t[key] for t in tables]
        if all(x is None for x in triple):
            locations[key] = None
        else:
            check(None not in triple, "input validity inconsistent")
            xy = candidate(maps, mask, np.array(triple))
            check(xy is not None, "no compatible centre for "+key)
            locations[key] = xy
    return locations


if __name__ == "__main__":
    for key, _, rec, maps, masks in predicted()[0]:
        pos = recover(rec, maps, masks["common"])
        errors = [abs(value(maps[k], kernel(*pos[x["key"]]))-x["height_m"])
                  for k in ("gs", "inverse", "joint") for x in rec["nominal"][k]["endpoints"]
                  if pos[x["key"]] is not None]
        print(key, len(errors)//3, max(errors))
