"""Western calibration. Does not read validation scores or fit to validation windows."""
from pair2010 import (DIGEST, SPLIT, emit, enclose, gb, np, peak, profile, run,
                      sha, sweep_grid, table)


def joint(cost):
    if cost.shape != (41, 81, 5, 5):
        raise ValueError("wrong search domain")
    di, zi = np.divmod(cost.reshape(-1, 5, 5).argmax(axis=0), 81)
    y, x = np.indices((5, 5))
    d = -10+.5*(di+peak(cost[:, zi, y, x], di))
    h = -40+zi+peak(cost[di, :, y, x].transpose(2, 0, 1), zi)
    return dict(d_px=np.median(d), d_q10=np.quantile(d, .1), d_q90=np.quantile(d, .9),
                h_median_m=np.median(h), median_peak=np.median(cost[di, zi, y, x]),
                d_edge=int(((di == 0) | (di == 40)).sum()),
                h_edge=int(((zi == 0) | (zi == 80)).sum()))


def coefficients(rows):
    if [r["site"] for r in rows] != SPLIT["west"]:
        raise ValueError("require exactly the western sites in order")
    good = [r for r in rows if r["status"] == "ok"]
    if len(good) < 12:
        raise ValueError("inadequate training denominator")
    t = np.array([(r["line2_px"]-5120)/1000 for r in good])
    d = np.array([r["d_px"] for r in good])
    i, j = np.triu_indices(len(t), 1)
    keep = np.abs(t[i]-t[j]) >= .2
    if not keep.any():
        raise ValueError("insufficient line span")
    b = np.median((d[i]-d[j])[keep]/(t[i]-t[j])[keep])
    return dict(global_px=np.median(d), a_px=np.median(d-b*t), b_px_per_kline=b,
                line_pairs=int(keep.sum()), n=len(good), t_range=[t.min(), t.max()])


def fit(s):
    """Estimate a single 2010 pair line half-difference from western sites."""
    rows = []
    for key in SPLIT["west"]:
        row = dict(site=key, status="ok")
        rows.append(row)
        try:
            grid = sweep_grid(s, key, row)
            for i, uv in grid.items():
                enclose(row, i, uv, 10.)
            row.update(joint(np.stack([profile(s, grid, d) for d in np.arange(-10., 10.25, .5)])))
        except gb.TileRejected as exc:
            row["status"] = exc.code
        print(key, row["status"], row.get("d_px"), flush=True)
    data = table(rows)
    model = dict(plan_sha256=DIGEST, west_sha256=sha(data.encode()), **coefficients(rows))
    print(emit(model))
    return {"west.csv": data, "fit.json": emit(model)}


if __name__ == "__main__":
    run(fit)
