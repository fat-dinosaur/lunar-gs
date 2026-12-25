"""Additional geometric counterexamples, independent of the admission rule."""
import argparse
import json
from metadata import CACHE, HERE, Archive, np, save
from split import R, R_MIN, load_exposure, norm, witness

STEP = 500.
LIMIT = 105000.


def reverse_hit(a, b, hit):
    """Recover the recorded common point independently from each camera by stable roots."""
    points, clearances = [], []
    for cam, name in ((a, "source"), (b, "target")):
        u, v = hit[name]
        if not 0 < u < 511 or not 0 < v < 511:
            raise ValueError("witness outside image")
        ray = cam.Q @ np.linalg.solve(cam.K, [u+.5, v+.5, 1.])
        c = cam.C@cam.C-hit["radius_m"]**2
        k = -ray@cam.C
        delta = k*k-(ray@ray)*c
        if c <= 0 or k <= 0 or delta <= 0:
            raise ValueError("invalid near-side witness")
        d = c/(k+np.sqrt(delta))
        point = cam.C+ray*d
        points.append(point)
        clearances.append((cam.C-point)@point/norm(point))
    discrepancy = float(norm(points[0]-points[1]))
    if discrepancy > 1e-5 or min(clearances) <= 0:
        raise ValueError("common point failed replay")
    return discrepancy, float(min(clearances))


def disk(pool, r):
    # Cartesian XY on the southern hemisphere, fixed 500 m lattice. All computations
    # are continuous projections, never image reads or raster-derived masks.
    q = np.arange(-LIMIT, LIMIT+STEP, STEP)
    y, x = np.meshgrid(q, q, indexing="ij")
    xy = np.column_stack([x.ravel(), y.ravel()])
    p = np.column_stack([xy, -np.sqrt(r*r-norm(xy)**2)])
    seen = np.zeros(len(p), bool)
    for _, cam in pool:
        active = np.flatnonzero(~seen)
        point = p[active]
        elevation = (point@cam.C-r*r)/r
        camera = (point-cam.C)@np.linalg.inv(cam.Q).T
        Kp = camera @ cam.K.T
        keep = (Kp[:, 2] > 1.) & (elevation > 1.)
        keep &= ((Kp[:, :2] >= 1.5*Kp[:, 2:]) & (Kp[:, :2] <= 510.5*Kp[:, 2:])).all(axis=1)
        seen[active[keep]] = True
    seen = seen.reshape(x.shape)
    padded = np.pad(seen, 3)
    excluded = np.zeros_like(seen)
    for u in range(-3, 4):
        for v in range(-3, 4):
            if u*u + v*v <= 9:
                excluded |= padded[3+v:3+v+len(q), 3+u:3+u+len(q)]
    # A point within a certified cell has a visible witness at most this far away.
    # XY -> 3D surface has differential norm <= r/sqrt(r^2 - rho_max^2).
    half_diag = STEP/np.sqrt(2.)
    rho_max = np.sqrt(2.)*(LIMIT+STEP/2)
    chord = (3*STEP+half_diag)*r/np.sqrt(r*r-rho_max**2)
    maximum = 2*r*np.arcsin(chord/(2*r))
    if maximum >= 2000:
        raise ValueError("grid too coarse for a 2 km exclusion certificate")
    rho = np.hypot(x, y)
    cap = r*np.sin(np.deg2rad(3.))
    # Count all cells that could touch the prescribed cap, including partial cells.
    test = rho <= cap+half_diag
    unknown = ~excluded & test
    disk_radius = min([LIMIT]+list(rho[~excluded]-half_diag))
    return dict(radius_m=r, cap_xy_radius_m=cap, lattice_cells=int(test.sum()),
                cells_without_certificate=int(unknown.sum()),
                max_separation_to_visible_m=maximum,
                certified_open_disk_xy_m=max(0., disk_radius),
                certified_cap=not unknown.any())


def run():
    _, known = load_exposure()
    source = Archive(False)
    batch = source.get("nadir", range(600))
    lookup = dict(known)
    report = {}
    for layer in ("census", "prefix"):
        rows = json.loads((HERE / (layer+".json")).read_text(encoding="utf-8"))
        distances, clearances, literature = [], [], []
        if len(rows) != len(source.design[layer]):
            raise ValueError("incomplete rows")
        for item, row in zip(source.design[layer], rows):
            if item["label"] != row["label"]:
                raise ValueError("changed order")
            scene = item["label"].split("/")[0]
            i = item["even_ids"][0]
            a = batch[i] if layer == "census" else source.get(scene, [i])[0]
            if a.identity() != row["pose_ids"][0]:
                raise ValueError("identity mismatch")
            extra = witness(a, known, R-4350.)
            if extra:
                literature.append(item["label"])
            for record in (row["witness_min"], row["witness_nominal"], extra):
                if record:
                    d, c = reverse_hit(a, lookup[record["other"]], record)
                    distances.append(d)
                    clearances.append(c)
        report[layer] = dict(checked=len(distances), largest_replay_error_m=max(distances),
                             min_normal_clearance_m=min(clearances),
                             also_witness_at_minus4350=len(literature))
    report["sphere_probes"] = [disk(known, r) for r in (R_MIN, R-4350., R, R+1850.)]
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    result = run()
    save(CACHE / "posthoc.json", result)
    if args.verify and ((HERE / "posthoc.json").read_text() != (CACHE / "posthoc.json").read_text()):
        raise ValueError("changed geometric diagnostic")
    print(result)
