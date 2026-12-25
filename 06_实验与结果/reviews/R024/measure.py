"""Independent raw-mask, search, support, surface and missingness audit."""
from locked import (METHODS, MID, STEP, TOTAL, SHAPE, IDS, HERE, np, json, asjson,
                    joined, check, table)
from first import first
from disc import kernel, value, margin, EPS

Y, X = (np.indices(SHAPE)-MID)*STEP
ANGLE = np.floor((np.degrees(np.arctan2(X, -Y)) % 360)/45).astype(int)
ANGLE[MID, MID] = -1
C0 = kernel(0., 0.)


def orientation(z, base, slopes):
    # Rebuild the two image-plane maps in pixels. The Jacobian of a bilinear
    # map has an affine determinant and is smallest at a cell vertex.
    xy = np.stack((X, Y), axis=-1)
    p = (xy+slopes*(z-base)[..., None])/STEP+MID
    ok = np.all((p >= 0) & (p <= 2*MID), axis=(0, 3))
    ex, ey = np.diff(p, axis=2), np.diff(p, axis=1)
    bad = np.zeros((2*MID, 2*MID), dtype=bool)
    for a in (ex[:, :-1], ex[:, 1:]):
        for b in (ey[:, :, :-1], ey[:, :, 1:]):
            bad |= ((a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]) <= 0).any(0)
    for i in (0, 1):
        for j in (0, 1):
            ok[i:i+2*MID, j:j+2*MID] &= ~bad
    return ok, int(bad.sum())


def error_stats(x):
    a = np.abs(x)
    return dict(mae_m=float(a.mean()), signed_m=float(x.mean()), rmse_m=float(np.mean(x*x)**.5),
                p95_m=float(np.quantile(a, .95)), max_m=float(a.max()))


def scalar(x, ok=True):
    return float(x) if ok and np.isfinite(x) else None


def search(r, h, b):
    q, sp = r["chosen"], r["sparse"]
    chosen_h, chosen_b = q["height_m"], q["bias_px"]
    mode = r["modes"]["balanced"]
    other = r["modes"]["intensity"]
    for v in (mode, other):
        peaks = v["refined"]
        check(len(peaks) >= 2 and v["status"] == "ok" and
              abs(peaks[0]["score"]-peaks[1]["score"]-v["gap"]) < 1.e-10, "retained competitor")
        check(v["n_evaluated"] == v["n_heights"]*25 and
              v["last_m"]-v["first_m"] == (v["n_heights"]-1)*16, "height layers")
    rivals = [x["score"] for x in r["refined_challengers"] if x and
              (abs(x["height_m"]-chosen_h) > 20 or abs(x["bias_px"]-chosen_b) > 3)]
    gap = q["score"]-max(rivals)
    check(gap >= .075 and abs(gap-r["competitor_gap"]) < 1.e-12, "second veto")
    sp_ok = sp["status"] == "ok"
    conflict = sp_ok and (abs(sp["height_m"]-chosen_h) > 30 or abs(sp["bias_px"]-chosen_b) > 1.5)
    check(sp["comparison"] == ("conflict" if conflict else "consistent" if sp_ok else "unavailable"), "sparse")
    return dict(status=r["status"], height_ref_m=h, row_ref=b, dz_m=chosen_h-h, db_row=chosen_b-b,
                layers=mode["n_heights"], first_m=mode["first_m"], last_m=mode["last_m"],
                edge_distance_m=min(chosen_h-mode["first_m"], mode["last_m"]-chosen_h),
                gap=gap, balanced_gap=mode["gap"], intensity_gap=other["gap"],
                peak_height_diff_m=chosen_h-other["refined"][0]["height_m"],
                peak_bias_diff=chosen_b-other["refined"][0]["bias_px"], sparse_n=sp["support"],
                sparse_status=sp["status"], comparison=sp["comparison"],
                sparse_dz_m=sp["height_m"]-h if sp_ok else None,
                sparse_db_row=sp["bias_px"]-b if sp_ok else None)


def run(cases, pin):
    st, fields, sectors, missing, counts = [], [], [], [], []
    verdict = first(cases, pin)
    check((HERE/"first.json").read_bytes() == asjson(verdict), "pre-report decision")
    for (key, r, a, masks, truth, b), item in zip(cases, verdict["cases"], strict=True):
        result = r["result"]
        t0 = float(truth[MID, MID])
        cm, fx, pre, good = (masks[k] for k in ("common", "fixed", "ready", "finite"))
        plane = result["chosen"]["height_m"]+sum(u*v for u,v in zip(a["plane_offset_es"], (1., X, Y)))
        check(np.allclose(plane, a["plane"], rtol=0., atol=1.e-9), "plane offset or sign")
        check(np.allclose(a["plane"]+a["residual_init_m"], a["stereo"], atol=1.e-10, rtol=0.,
                          equal_nan=True), "stereo baseline")
        for name in METHODS[1:]:
            mask, bad = orientation(a[name], plane, a["slopes"])
            check(np.array_equal(mask, a[name+"_inside"]), "orientation "+name)
            counts.append(dict(case=key, method=name, reversed_cells=bad, rejected=int((good & ~mask).sum()),
                               within_ready=int((pre & ~mask).sum())))
        st.append(dict(case=key, **search(result, t0, b), finite=int(good.sum()), init_missing=int((~good).sum()),
                       new_invalid=int((good & ~fx).sum()), usable_lost=int((fx & ~pre).sum()),
                       orientation_lost=int((pre & ~cm).sum()), common=int(cm.sum()), coverage=float(cm.mean()),
                       missing=int((~cm).sum()), center_point=bool(cm[MID, MID]), disc_ok=margin(cm, 0, 0)>EPS,
                       center_clearance_m=margin(cm, 0, 0), qualified=item["pass_case"], dangerous=item["dangerous"]))
        for j in range(-1, 8):
            who = ANGLE == j
            sectors.append(dict(case=key, sector=j, planned=int(who.sum()), missing=int((who & ~cm).sum()),
                                orientation_lost=int((who & pre & ~cm).sum()), init_missing=int((who & ~good).sum()),
                                other_missing=int((who & good & ~pre).sum())))
        for label, domain in (("common", cm), ("fixed", fx)):
            ok = margin(domain, 0, 0) > EPS
            for name in METHODS:
                z = a[name]
                val = value(z, C0) if ok else None
                center = scalar(z[MID, MID], domain[MID, MID])
                if label == "common":
                    old = r["nominal"][name]["center_disc_m"]
                    check((old is None and not ok) or (ok and abs(old-val) < 1.e-6), "forecast D5 center")
                fields.append(dict(case=key, domain=label, method=name, n=int(domain.sum()),
                                   coverage=float(domain.mean()), center_truth_m=t0, center_m=center,
                                   center_err_m=center-t0 if center is not None else None,
                                   d5_truth_m=value(truth, C0), d5_m=val,
                                   d5_err_m=val-value(truth, C0) if ok else None,
                                   excluded=int((good & ~a[name+"_inside"]).sum()) if name != "plane" else 0,
                                   **error_stats(z[domain]-truth[domain])))
        # Diagnostics only. Do not feed any missing-data value back into the matched comparison.
        sy, sx = np.gradient(truth, STEP)
        slope = np.rad2deg(np.arctan(np.hypot(sy, sx)))
        for label, select in (("common", cm), ("lost", ~cm), ("no_stereo", ~good),
                              ("initial_gate", good & ~fx), ("usable", fx & ~pre), ("orientation", pre & ~cm)):
            err = (plane-truth)[select]
            missing.append(dict(case=key, group=label, n=int(select.sum()),
                                plane_abs_mean_m=float(abs(err).mean()) if err.size else None,
                                plane_abs_max_m=float(abs(err).max()) if err.size else None,
                                mean_slope_deg=float(slope[select].mean()) if err.size else None))
    return {"cases.csv": table(st), "surfaces.csv": table(fields), "missing.csv": table(missing),
            "direction.csv": table(counts), "sectors.csv": table(sectors)}


def store(outputs, create):
    for name, content in outputs.items():
        if create:
            with (HERE/name).open("xb") as f:
                f.write(content)
        else:
            check((HERE/name).read_bytes() == content, "changed "+name)


if __name__ == "__main__":
    import sys
    store(run(*joined()), sys.argv[1:] == ["--create"])
    print("Verified five cases, two domains, six surfaces, 25 orientation masks and nine spatial bins")
