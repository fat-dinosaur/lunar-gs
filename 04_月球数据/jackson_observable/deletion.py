"""Exploratory deletion sensitivity. Keep the original weights, including the zeroed rows."""
from layout import np, load, footprints, check, SPECS
from waves import operators, weighted, moments, extreme, vectors, ANGLES
from run import put


def sensitivity(g, fp):
    q = operators(g, fp)[0]["joint"]
    ans = []
    masks = [("orbit", str(t), g.track != t) for t in g.gt]
    masks += [("channel", str(i+1), g.channel[:, i] == 0) for i in range(5)]
    masks += [("pair", "3-4", g.cat != "3-4"), ("keep_pair", "3-4", g.cat == "3-4")]
    for wl in (12., 16., 24., 32., 40., 64.):
        x, y = weighted(g, fp, vectors(wl), False)
        projected = x-q.T@(q@x), y-q.T@(q@y)
        for kind, key, mask in masks:
            keep = np.flatnonzero(mask)
            if kind == "orbit":
                # Disjoint support. Deleting a whole block commutes with blockwise projection.
                u, v = projected
                u, v = u[keep], v[keep]
            else:
                # Removing one channel changes each orbit's column space. Fit again on surviving rows.
                orig = np.column_stack((g.channel, g.d))*np.sqrt(g.w[:, None])
                u, v = x[keep].copy(), y[keep].copy()
                for orbit in g.gt:
                    sel = g.track[keep] == orbit
                    if not sel.any():
                        continue
                    z = orig[keep[sel]]
                    data = np.hstack((u[sel], v[sel]))
                    resid = data-z@np.linalg.lstsq(z, data, rcond=1.e-10)[0]
                    u[sel], v[sel] = np.split(resid, 2, axis=1)
            mass = g.w[mask].sum()
            for typ, (a, b) in {"raw": (x[keep], y[keep]), "joint": (u, v)}.items():
                lo, hi, phi = extreme(moments(a, b))
                j = lo.argmin()
                check(mass > 0., "empty subdesign")
                ans.append(dict(study=g.name, wavelength_m=wl, mode=typ, deletion=kind, key=key,
                                kept_edges=len(keep), kept_mass=mass, zero_filled=lo[j],
                                conditional=lo[j]/np.sqrt(mass), weak_deg=ANGLES[j], phase=phi[j]))
    return ans


def extra():
    out = []
    for study in SPECS:
        g = load(study)
        out.extend(sensitivity(g, footprints(g.xy)))
    put("drop.csv", out)


if __name__ == "__main__":
    extra()
