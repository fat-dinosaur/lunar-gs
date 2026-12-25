"""Post-analysis diagnostic only. No new 2010 pixels, shifts, gates or selection."""
from evaluate import load_fit, read_rows
from pair2010 import (HERE, ORDER, ROLES, emit, gb, grid_to_moon, json, mismatch, np,
                      run, sampled, table)


def second(h):
    """Ten second differences. Exact null on any plane in the local grid."""
    return np.r_[h[:, 0]-2*h[:, 2]+h[:, 4], h[0, :]-2*h[2, :]+h[4, :]]


def directions(s, key):
    pair, model = s.site(key)
    # Central differences about the frozen z=0 origin, steps +/-0.5 m.
    delta = np.eye(3)*.5/[.6, .6, 1.]
    xyz = grid_to_moon(pair, model, [gb.MID, gb.MID, 0.]+np.vstack((delta, -delta)))
    dz, line = [], []
    for i in (2, 3):
        cam = s.cams[gb.PIDS[i]]
        uv = np.array([cam.project(p) for p in xyz])
        jac = (uv[:3]-uv[3:]).T
        dz.append(np.linalg.solve(jac[:, :2], jac[:, 2]))
        line.append(np.linalg.solve(jac[:, :2], np.array([0., 1.])))
    a, b = dz[0]-dz[1], line[0]+line[1]
    A, B = np.linalg.norm(a), np.linalg.norm(b)
    return dict(dh_m_per_m=A, dd_m_per_px=B,
                angle_deg=np.degrees(np.arccos(np.clip((a@b)/(A*B), -1., 1.))),
                parallel_m_per_px=(a@b)/(A*A), shear=pair.shear)


def explain(s):
    """Describe geometry and residual shape without adjusting any surface."""
    load_fit()
    checks = json.loads((HERE/"checks.json").read_bytes())
    for name in ("profiles.csv", "scores.csv"):
        gb.guard_file(HERE/name, checks["hashes"][name])
    profiles = read_rows(HERE/"profiles.csv")
    scores = {r["site"]: r for r in read_rows(HERE/"scores.csv") if r["model"] == "stereo"}
    rows = []
    for key in ORDER:
        row = dict(site=key, split=ROLES[key], status=scores[key]["diagnostic_status"])
        rows.append(row)
        if row["status"] != "ok":
            continue
        row.update(directions(s, key))
        group = [r for r in profiles if r["site"] == key and r["shift"] == "global"]
        if [(float(r["y_prime_m"]), float(r["x_m"])) for r in group] != [
                (y, x) for y in (-9.6, -4.8, 0., 4.8, 9.6) for x in (-9.6, -4.8, 0., 4.8, 9.6)]:
            raise ValueError("profile order")
        target = np.array([float(r["h_m"]) for r in group]).reshape(5, 5)
        source = sampled(s.sources[key]["stereo"])[1::2, 1::2]
        if abs(mismatch(source, target)-float(scores[key]["global_mae_m"])) > 2e-9:
            raise ValueError("disagrees with original relief score")
        diff = target-source
        row.update(median_target_minus_stereo_m=np.median(diff),
                   curvature_flat_m=np.mean(abs(second(target))),
                   curvature_stereo_m=np.mean(abs(second(target)-second(source))),
                   curvature_inverted_m=np.mean(abs(second(target)+second(source))))
    if set(s._strips) != set(gb.PRIMARY):
        raise RuntimeError("must not reopen target pixels for post-analysis")
    valid = [r for r in rows if r["split"] == "east" and r["status"] == "ok"]
    out = dict(stage="exploratory after primary analysis", east_n=len(valid))
    for field in ("angle_deg", "dh_m_per_m", "dd_m_per_px", "parallel_m_per_px",
                  "median_target_minus_stereo_m", "shear"):
        v = [r[field] for r in valid]
        out[field] = dict(median=np.median(v), min=min(v), max=max(v))
    for field in ("curvature_flat_m", "curvature_inverted_m"):
        v = np.array([r[field]-r["curvature_stereo_m"] for r in valid])
        out[field+"_minus_stereo"] = dict(median=np.median(v), wins=int((v > 0).sum()))
    print(emit(out))
    return {"geometry.csv": table(rows), "geometry.json": emit(out)}


if __name__ == "__main__":
    run(explain)
