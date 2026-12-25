"""Post hoc diagnostics, never used to change the matched domain or eligibility."""
from locked import HERE, METHODS, SHAPE, STEP, np, table, joined
from measure import store


def incident(mask):
    quad = mask[:-1, :-1] & mask[:-1, 1:] & mask[1:, :-1] & mask[1:, 1:]
    counts = np.zeros(mask.shape, int)
    for i in (0, 1):
        for j in (0, 1):
            counts[i:i+quad.shape[0], j:j+quad.shape[1]] += quad
    return counts


def diagnostics(cases):
    tail, points, missing = [], [], []
    for case, _, m, masks, truth, _ in cases:
        for domain in ("finite", "fixed", "common"):
            ok = masks[domain]
            counts = incident(ok)
            missing.append(dict(case=case, domain=domain, n=int(ok.sum()),
                                **{f"incident_{j}": int((counts[ok] == j).sum()) for j in range(5)}))
            for method in METHODS:
                err = m[method]-truth
                large = ok & (np.abs(err) > 40.)
                tail.append(dict(case=case, domain=domain, method=method, n=int(ok.sum()),
                                 above_2=int((abs(err[ok]) > 2).sum()), above_5=int((abs(err[ok]) > 5).sum()),
                                 above_20=int((abs(err[ok]) > 20).sum()), above_40=int(large.sum()),
                                 above_40_no_quad=int((large & (counts == 0)).sum()),
                                 max_abs_m=float(abs(err[ok]).max()),
                                 large_sse_fraction=float(np.sum(err[large]**2)/np.sum(err[ok]**2))))
                if method != "gs" or domain != "common":
                    continue
                for i, j in zip(*np.where(large)):
                    y1, y2 = max(i-1, 0), min(i+2, SHAPE[0])
                    x1, x2 = max(j-1, 0), min(j+2, SHAPE[1])
                    move = m["slopes"][:, i, j]*(m[method][i,j]-m["plane"][i,j])/STEP
                    points.append(dict(case=case, row=i, col=j, incident_common=counts[i, j],
                                       incident_stereo=incident(masks["finite"])[i, j],
                                       adjacent8_common=int(ok[y1:y2, x1:x2].sum()-1),
                                       coverage=m["gs_coverage"][i,j], peak=m["peak"][i,j], gap=m["gap"][i,j],
                                       x_shift1_px=move[0, 0], x_shift2_px=move[1, 0],
                                       **{k+"_error_m": m[k][i,j]-truth[i,j] for k in ("raw", *METHODS)}))
    return {"tails.csv": table(tail), "incident.csv": table(missing), "extremes.csv": table(points)}


if __name__ == "__main__":
    import sys
    store(diagnostics(joined()[0]), sys.argv[1:] == ["--create"])
    print("Post hoc local risk inventory verified")
