"""Exploratory interior test after inspecting edge concentration of the shared near-null."""
from layout import load, lattice, np, footprints, SPECS, check, N
from packet import basis, K, DIM
from run import put


def interior(g, fp):
    grid = basis(lattice)
    _, sv, vh = np.linalg.svd(fp@grid, full_matrices=False)
    # Absolute bound for the entire unweighted vector of all published footprint perturbations.
    weak = vh[sv <= 1.e-8]
    check(len(weak) > 0, "no weak subspace")
    pts = lattice[(np.linalg.norm(lattice, axis=1) <= 48) & ((lattice % 3) == 0).all(axis=1)]
    trial = footprints(pts)@grid
    z = trial@weak.T
    norm = np.linalg.norm(z, axis=1)
    j = np.argmax(norm)
    unit = z[j]@weak/norm[j]
    image = grid@unit
    peak = np.max(abs(image))
    v = unit/peak
    image /= peak
    values = fp@image
    edges = values[g.b]-values[g.a]
    center = (footprints([pts[j]])@image)[0]
    check(np.linalg.norm(values)*peak <= 1.001e-8 and abs(center*peak-norm[j]) < 1.e-8, "interior residual")
    check(abs(np.linalg.norm(unit)-1) < 1.e-8, "unit coefficients")
    field = image.reshape(N, N)[:-1, :-1]
    rr = np.linalg.norm(lattice, axis=1).reshape(N, N)[:-1, :-1]
    frac = np.sum(field[rr <= 48]**2)/np.sum(field**2)
    result = dict(study=g.name, dimension=DIM, weak=len(weak), trials=len(norm), east_m=pts[j, 0],
                  north_m=pts[j, 1], nearest_disk_center_m=min(np.linalg.norm(g.xy-pts[j], axis=1)),
                  d5_peak1=center, d5_rms1=norm[j], rms_grid=1/peak, energy_r48=frac,
                  l2_spot_rms1=np.linalg.norm(values)*peak, max_spot=max(abs(values)), max_edge=max(abs(edges)),
                  weighted_edge=np.sqrt(g.w@(edges*edges)))
    coeff = [dict(study=g.name, k_e=e, k_n=n, cosine=v[i], sine=v[len(K)+i]) for i, (e, n) in enumerate(K)]
    return result, coeff


def extra():
    out, coef = [], []
    for study in SPECS:
        g = load(study)
        info, c = interior(g, footprints(g.xy))
        out.append(info)
        coef.extend(c)
    put("interior.csv", out)
    put("interior_coefficients.csv", coef)


if __name__ == "__main__":
    extra()
