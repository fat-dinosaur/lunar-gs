"""Post-scan finite-cover tests. Physical input is horizontal geometry only."""
from layout import load, footprints, lattice, np, check, SPECS, sha, HERE
from waves import operators, extreme, moments, THRESH, WL
from packet import basis, K, DIM
from run import put

BANDS = (12., 16., 24., 32., 48., 64.)
LIMIT = 120000
SLACK = 1.e-10


def capability(g, fp):
    ops, lips = operators(g, fp)
    q = ops["joint"]
    d = (fp[g.b]-fp[g.a]).multiply(np.sqrt(g.w)[:, None]).tocsr()
    cols = np.unique(d.indices)
    d = d[:, cols]

    def evaluate(f):
        blocks = []
        for start in range(0, len(f), 128):
            t = (2*np.pi*lattice[cols])@f[start:start+128].T
            a, b = d@np.cos(t), -(d@np.sin(t))
            x, y = a-q.T@(q@a), b-q.T@(q@b)
            lo, hi, phi = extreme(moments(x, y))
            # Explicit rotation at the estimated singular direction, avoiding subtraction near zero.
            z = np.radians(phi)
            lo = np.linalg.norm(x*np.cos(z)+y*np.sin(z), axis=0)
            blocks.append(np.stack((lo, phi), axis=-1))
        return np.vstack(blocks)

    return evaluate, lips["p1d5"]


def cover(g, evaluate, lip, short, long=None):
    radial = long is not None
    if radial:
        # Two squares, east >= 0. West is equivalent on replacing phase by its negative.
        half = .5/short
        cells = np.array([[half, half], [half, -half]])
    else:
        long = short
        half = np.radians(.25)
        cells = np.radians(np.arange(0., 180., .5))
    n, accepted, lower, best = 0, 0, np.inf, (np.inf, 0., 0., 0.)
    status = "unresolved"
    for depth in range(14 if radial else 11):
        if radial:
            nearest = np.linalg.norm(np.maximum(abs(cells)-half, 0.), axis=1)
            farthest = np.linalg.norm(abs(cells)+half, axis=1)
            cells = cells[(nearest <= 1/short+1e-14) & (farthest >= 1/long-1e-14)]
            f = cells
            delta = np.sqrt(2.)*half
        else:
            f = np.column_stack((np.sin(cells), np.cos(cells)))/short
            delta = 2*np.sin(.5*half)/short
        if not len(cells):
            status = "strong"
            break
        if n+len(f) > LIMIT:
            break
        lo, phi = evaluate(f).T
        n += len(f)
        norm = np.linalg.norm(f, axis=1)
        good = (norm >= 1/long) & (norm <= 1/short) if radial else np.ones(len(f), bool)
        if np.any(good):
            j = np.argmin(np.where(good, lo, np.inf))
            item = lo[j], 1/norm[j], np.degrees(np.arctan2(*f[j])), phi[j]
            best = min(best, item)
        bound = lo-lip*delta-SLACK
        done = bound > THRESH
        if np.any(done):
            lower = min(lower, min(bound[done]))
            accepted += int(sum(done))
        if best[0]+SLACK < THRESH:
            status = "weak_witness"
            break
        if done.all():
            status = "strong"
            break
        half *= .5
        if radial:
            shifts = np.array([[1, 1], [-1, -1], [1, -1], [-1, 1]])*half
            cells = (cells[~done, None, :]+shifts).reshape(-1, 2)
        else:
            cells = (cells[~done, None]+np.array([-half, half])).ravel()
    check(np.isfinite(best[0]), "no feasible directional sample")
    return dict(study=g.name, domain="band" if radial else "angle", short_m=short, long_m=long,
                decision=status, proved_lower=lower if status == "strong" else 0.,
                sample_upper=best[0]+SLACK, sampled_m=best[1], sampled_deg=best[2] % 180,
                sampled_phase=best[3] if 0 <= best[2] < 180 else (-best[3]) % 180, centers=n,
                accepted_cells=accepted, depth=depth, lipschitz=lip)


def shared(g, fp):
    grid = basis(lattice)
    a = fp@grid
    _, sv, vh = np.linalg.svd(a, full_matrices=False)
    v = vh[-1]
    image = grid@v
    signed = image[np.argmax(abs(image))]
    image /= signed
    v /= signed
    endpoint = fp@image
    z = endpoint[g.b]-endpoint[g.a]
    info = dict(study=g.name, constraints=len(endpoint), dimension=DIM, min_sigma=sv[-1], max_sigma=sv[0],
                rms_grid=np.sqrt(np.mean(image.reshape(129, 129)[:-1, :-1]**2)),
                peak_grid=max(abs(image)), max_spot=max(abs(endpoint)), max_edge=max(abs(z)),
                weighted_rms_edge=np.sqrt(g.w@(z*z)), coeff_norm=np.linalg.norm(v))
    coeff = [dict(study=g.name, k_e=e, k_n=n, cosine=v[i], sine=v[len(K)+i]) for i, (e, n) in enumerate(K)]
    return info, coeff


def extend():
    check(sha((HERE/"EXTENSION.md").read_bytes()) ==
          "6fd7de28a4e18e80018c8dac27e247c02df6676e7c26176204ad1cebdb60285d", "changed supplement")
    rows, shared_info, coef = [], [], []
    for study in SPECS:
        g = load(study)
        fp = footprints(g.xy)
        evaluate, lip = capability(g, fp)
        for t in WL[(WL >= 12) & (WL <= 64)]:
            rows.append(cover(g, evaluate, lip, t))
        for a, b in zip(BANDS, BANDS[1:]):
            result = cover(g, evaluate, lip, a, b)
            rows.append(result)
            print(study, a, b, result["decision"], result["centers"], result["proved_lower"],
                  result["sample_upper"], flush=True)
        summary, coefs = shared(g, fp)
        shared_info.append(summary)
        coef.extend(coefs)
        print(study, "shared max spot", summary["max_spot"], flush=True)
    put("cover.csv", rows)
    put("shared.csv", shared_info)
    put("shared_coefficients.csv", coef)


if __name__ == "__main__":
    extend()
