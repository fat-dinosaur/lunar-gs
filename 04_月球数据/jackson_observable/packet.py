"""Finite periodic nodal subspace, D5 on the nonperiodic 129² sheet. No terrain samples."""
from layout import N, STEP, lattice, np, check, footprints, rank_graph

PERIOD = (N-1)*STEP
K = np.array([(e, n) for e in range(17) for n in range(-16, 17)
              if (e > 0 or n > 0) and 9 <= e*e+n*n <= 256])
DIM = 2*len(K)
EPS = 1.e-10


def basis(coords):
    angle = coords@(K.T*(2*np.pi/PERIOD))
    return np.sqrt(2.)*np.concatenate((np.cos(angle), np.sin(angle)), axis=1)


def maximize(h, center):
    """Cauchy-Schwarz equality on ker h. Positive orientation by construction."""
    _, s, v = np.linalg.svd(h, full_matrices=False)
    rank = int((s > EPS*s[0]).sum())
    v = v[:rank]
    z = center-(center@v.T)@v
    norm = np.linalg.norm(z)
    check(norm > 1.e-9, "no nonzero central response")
    unit = z/norm
    check(abs(center@unit-norm) < 1.e-8 and np.max(abs(h@unit)) < 1.e-8, "constrained solution")
    return unit, rank


def experiment(g, fp):
    grid = basis(lattice)
    atom = fp@grid
    center_op = footprints([[0., 0.]])
    center = (center_op@grid)[0]
    # Full grid code (one common coefficient vector in local EN at every site).
    response = np.sqrt(g.w[:, None])*(atom[g.b]-atom[g.a])
    sv = np.linalg.svd(response, compute_uv=False)
    sv = np.pad(sv, (0, DIM-len(sv)))
    rank = int(np.sum(sv > EPS*sv[0]))
    singular = [dict(study=g.name, index=i+1, gain=s, relative=s/sv[0]) for i, s in enumerate(sv)]
    records, coef = [], []
    anchors = {s: rank_graph(g.a[ix], g.b[ix]) for s, ix in g.gs.items()}
    chosen = min(g.gs, key=lambda i: (-anchors[i], g.ids[i]))
    for s, ix in g.gs.items():
        # Include even those selected spots with no accepted within-frame neighbour.
        pts = np.flatnonzero(g.point_site == s)
        h = atom[pts]
        unit, r = maximize(h, center)
        direct = h@unit
        residual = np.max(abs((atom[g.b[ix]]-atom[g.a[ix]])@unit))
        value = center@unit
        records.append(dict(study=g.name, window=g.ids[s], mass=g.w[ix].sum(), original_spots=len(pts),
                            endpoint_rank=anchors[s], observation_rank=r, null_dim=DIM-r,
                            center_d5_for_rms1=value, fraction_of_free_max=value/np.linalg.norm(center),
                            max_abs_spot=max(abs(direct)), max_abs_edge=residual))
        if s == chosen:
            image = (grid@unit).reshape(N, N)
            rms = np.sqrt(np.mean(image[:-1, :-1]**2))
            peak = np.max(abs(image))
            center_check = (center_op@image.ravel())[0]
            spot_check = np.max(abs(fp[pts]@image.ravel()))
            check(abs(rms-1) < 1.e-8 and spot_check < 1.e-8 and abs(value-center_check) < 1.e-8,
                  "grid replay failed")
            demo = dict(window=g.ids[s], rank_D=anchors[s], grid_rms=rms, abs_peak=peak,
                        center_d5=value, center_peak1=value/peak, residual_peak1=spot_check/peak,
                        points=len(pts), mass=g.w[ix].sum())
            for i, (e, n) in enumerate(K):
                coef.append(dict(study=g.name, window=g.ids[s], k_e=e, k_n=n,
                                 cosine=unit[i], sine=unit[len(K)+i]))
    info = dict(period=PERIOD, dimension=DIM, shared_column_rank=rank, shared_null=DIM-rank,
                shared_sigma_max=sv[0], shared_sigma_min=sv[-1], shared_sigma_above_01=int((sv > .1).sum()),
                sum_max_edge_rank=sum(anchors.values()), independent_null_lower=DIM*len(anchors)-len(g.xy),
                independent_null_numeric=sum(r["null_dim"] for r in records),
                min_d5_fraction=min(r["fraction_of_free_max"] for r in records),
                max_spot=max(r["max_abs_spot"] for r in records), max_edge=max(r["max_abs_edge"] for r in records),
                demo=demo)
    check(max(info["max_spot"], info["max_edge"]) < 1.e-8, "all-window residual")
    return records, coef, singular, info
