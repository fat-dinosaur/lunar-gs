"""Local observability audit for E007. Does not import either prediction pipeline."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

from instrument import CONFIG, HERE, SET, np, require, summary

sys.path.insert(0, str(HERE.parent))
from lalt_orbit import runtime as rr

E2 = np.eye(4)[:, 2:]
OBS = E2[:, 0]
ROW = E2[:, 1]


def synth_cases():
    p = HERE.parent/"lalt_sim/released/held.json"
    require(hashlib.sha256(p.read_bytes()).hexdigest() == CONFIG["held_sha256"], "E007 recipe commitment")
    for split, cases in [("dev", CONFIG["dev"]), ("test", json.loads(p.read_bytes())["test"])]:
        for row in cases:
            yield f"{split}_{row['i']}", CONFIG["anchors_E_N"][row["i"]-1], row


def differential(cams, p, step=SET["jacobian_m"]):
    # Direct camera queries only. No cost volume, reconstruction or matching.
    axes = rr.esu(p)
    a = np.vstack([rr.jacobian(c, p, step) for c in cams.values()])
    m = np.column_stack([a, ROW])
    require(np.linalg.matrix_rank(m) == 4, "singular height/line system")
    return a, axes, m


def offsets(cams, p, a, axes, m):
    # 4 observations, a 3D nuisance location, and a relative line shift.
    source = np.hstack([c.project(p) for c in cams.values()])
    delta = np.linalg.solve(m, OBS)
    out = []
    for s in SET["second_sample_offset_px"]:
        q = p+axes@delta[:3]*s
        shifted = np.hstack([c.project(q) for c in cams.values()])+ROW*delta[3]*s
        out.append(dict(sample2_shift_px=s, apparent_height_m=float(np.linalg.norm(q)-np.linalg.norm(p)),
                        absorbed_line_px=float(delta[3]*s),
                        nonlinear_remaining_l2_px=float(np.linalg.norm(shifted-source-s*OBS))))
    return dict(unknown_line_height_per_coordinate_m=np.linalg.inv(m)[2].tolist(),
                known_line_height_per_coordinate_m=np.linalg.pinv(a)[2].tolist(),
                unknown_line_center_second_sample=out)


def patch(cams, center, height, step=SET["jacobian_m"]):
    """Project each point's free world coordinates out of two shared camera offset columns."""
    b = rr.esu(center)
    radii, xyz, proj = [], [], []
    for east in SET["patch_axis_m"]:
        for south in SET["patch_axis_m"]:
            u = center/np.linalg.norm(center)+(east*b[:, 0]+south*b[:, 1])/rr.R
            p = (rr.R+height)*u/np.linalg.norm(u)
            a, axes, _ = differential(cams, p, step)
            pinv = np.linalg.pinv(a)
            proj.append((np.eye(4)-a@pinv)@E2)
            radii.append(np.linalg.norm(p))
            xyz.append((p, axes, pinv))
    stacked = np.vstack(proj)
    sv = np.linalg.svd(stacked, compute_uv=False)
    # This is a local sensitivity calculation for a unit vector, not an image fit.
    coef = float(stacked[:, 1]@stacked[:, 0]/(stacked[:, 1]@stacked[:, 1]))
    residual, radial = [], []
    for (p, basis, pinv), r in zip(xyz, radii):
        q = p+basis@(pinv@(OBS-coef*ROW))
        radial.append(float(np.linalg.norm(q)-r))
        d = np.hstack([np.subtract(c.project(q), c.project(p)) for c in cams.values()])+coef*ROW-OBS
        residual.append(float(np.linalg.norm(d)))
    return dict(n_points=len(xyz), singular_values=sv.tolist(), weak_over_strong=float(sv[1]/sv[0]),
                absorbed_shared_line_px=coef, apparent_height_mean_m=float(np.mean(radial)),
                apparent_height_range_m=float(np.ptp(radial)), worst_remaining_l2_px=max(residual))


def lighting(cams, p, case):
    sp = cams.model.sp
    k = SET["ridge_m"]
    out, dirs = [], []
    coeff = math.hypot(*case["grade"])
    if case["bowl"]:
        _, _, sigma, depth = case["bowl"]
        coeff += depth*math.exp(-.5)/sigma
    coeff += case["waves"]*sum(amp*2*math.pi/w for amp, w, _ in CONFIG["waves_amplitude_period_angle_deg"])
    for c in cams.values():
        s, l = c.project(p)
        require(c.inside(s, l), "camera support")
        t = c.et(l)
        sun = 1000*sp.spkpos("SUN", t, rr.FRAME, "NONE", "MOON")[0]-p
        obs = c.pose(l)[0]-p
        i, e, g = [math.degrees(sp.vsep(x, y)) for x, y in [(p, sun), (p, obs), (obs, sun)]]
        dirs.append(sun)
        alpha = math.asin(1000*sp.bodvrd("SUN", "RADII", 3)[1][0]/np.linalg.norm(sun))
        inc = math.radians(i)
        out.append(dict(incidence_deg=i, emission_deg=e, phase_deg=g, angular_radius_deg=math.degrees(alpha),
                        sunward_blocker_grade=1/math.tan(inc),
                        observer_blocker_grade=1/math.tan(math.radians(e)),
                        step_sun_shadow_m=k*math.tan(inc), step_view_hidden_m=k*math.tan(math.radians(e)),
                        penumbra_flat_m=k*(math.tan(inc+alpha)-math.tan(inc-alpha)),
                        shadow_difference_m={str(di): k*(math.tan(math.radians(i+di))-math.tan(inc))
                                             for di in SET["synthetic_incidence_change_deg"]}))
    return dict(planar_slope_bound=coeff, sun_sep_deg=math.degrees(sp.vsep(*dirs)), views=out)


def audit(shared):
    records = {}
    with rr.pair(shared) as cams:
        period = cams[rr.PIDS[0]].period
        for key, ll, cfg in synth_cases():
            p = rr.world(*ll, cfg["base_m"])
            a, axes, m = differential(cams, p)
            records[key] = dict(center=offsets(cams, p, a, axes, m),
                                patch=patch(cams, p, cfg["base_m"]), lighting=lighting(cams, p, cfg),
                                supplementary_halfsteps={str(step): patch(cams, p, cfg["base_m"], step)
                                                         for step in (2, 8)})
    return dict(cases=records, period_s=period, detector=summary(period))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shared", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    record = audit(args.shared)
    text = json.dumps(record, allow_nan=False, indent=2)+"\n"
    if args.verify:
        require((HERE/"sensitivity.json").read_text(encoding="utf8") == text, "audit drift")
    else:
        (HERE/"sensitivity.json").write_text(text, encoding="utf8", newline="\n")
    for key, row in record["cases"].items():
        print(key, row["center"]["unknown_line_center_second_sample"][-1], row["patch"])
    print(record["detector"])


if __name__ == "__main__":
    main()
