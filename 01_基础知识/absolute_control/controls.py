"""Public optical picks, the DE421 array position and unmoved Apollo 11 hardware.
Coordinates in this module are east, north, up (ENU), not the ESU of affine_a11.
"""
import hashlib
from itertools import product

import numpy as np
from scipy.ndimage import label

# Wagner et al. (2024), Data behind Fig. 2, dbf2.txt, A11_LRRR.
PICKS = {"M150361817RC": [2273, 19581], "M150368601RC": [2092, 21320]}
DBF_LLR = (0.6734487, 23.47307, 1735472.352)
# Published Offset-sp, Offset-lp, added to the integer pick in the table.
DBF_OFFSETS = np.array([[2.044745345, 0.911480703], [-2.082171469, 1.782759083]])
# Williams et al. (2008), Tables 3, 4, 5. Last vector reordered to ENU.
PA = np.array([1591967.522, 690698.106, 21003.309])
ME = np.array([1591747.845, 691222.345, 20397.830])
PERMANENT = np.array([-0.148, -0.004, 0.373])
# Pustynski (2022), A11_objects_comments.txt, relative to landing pad centroid.
PANEL = np.array([-2.2003, -21.7455, 0.4379])
PANEL_CORNERS = np.array([[-2.3765, -21.9617, .3344], [-2.4204, -21.5647, .3517],
                          [-2.0194, -21.5005, .5358], [-1.9847, -21.9551, .5296]])
EVA = {"array": PANEL, "pad_mean": [0, 0, 0], "pse_base": [0.1323, -28.739, -0.1033],
       "pse_cylinder": [0.093, -28.7987, 0.275], "cover": [1.4125, -22.9987, -0.1761],
       "upper_fitting_plus_Z": [-2.6422, -0.7053, 2.9773]}
UP = ME / np.linalg.norm(ME)
EAST = np.cross([0, 0, 1], UP)
EAST /= np.linalg.norm(EAST)
BASIS = np.column_stack((EAST, np.cross(UP, EAST), UP))


def tide_light(pb, et):
    """Instantaneous unlagged degree-2 estimate including the static part. GM in km^3/s^2."""
    displacement = np.zeros(3)
    for body, gm in [("EARTH", 398600.4362), ("SUN", 1.3271244e11)]:
        pos = pb.sp.spkpos(body, et, pb.FRAME, "NONE", "MOON")[0]
        d = np.linalg.norm(pos)
        direction = pos/d
        c = UP @ direction
        scale = (gm/4902.80008) * (1737.4/d)**3 * 1737400
        displacement += scale * (0.03786*(3*c*c-1)/2*UP + 3*0.01050*c*(direction-c*UP))
    # Last body's position is the Sun. Local geometric direction at the target.
    east, north, up = (pos - ME/1000) @ BASIS
    return dict(total_enu_m=displacement @ BASIS,
                solar_elevation_deg=np.degrees(np.arctan2(up, np.hypot(east, north))),
                solar_azimuth_deg=np.degrees(np.arctan2(east, north)) % 360,
                shadow_en_per_m=-np.array([east, north])/up)


def read_strip(root, pid, meta):
    row = int(meta["first_line"])
    path = root / (pid + ".IMG")
    with path.open("rb") as f:
        f.seek(5064 + 2*5064*row)
        data = f.read(2*5064*512)
    if hashlib.sha256(data).hexdigest() != meta["sha256"]:
        raise ValueError(pid + " strip checksum")
    return np.frombuffer(data, dtype="<i2").reshape(512, 5064), row


def chip(img, uv, w, h):
    data, start = img
    u, v = np.rint(uv).astype(int)
    out = data[v-start-h:v-start+h+1, u-w:u+w+1].astype(float)
    if out.shape != (2*h+1, 2*w+1) or out.min() < -32752:
        raise ValueError("invalid CDR crop")
    return out


def spot(img, uv):
    patch = chip(img, uv, 4, 4)
    wide = chip(img, uv, 16, 16)
    if patch[4, 4] != patch.max() or np.sum(patch == patch.max()) != 1:
        raise ValueError("published coordinate is not the unique local peak")
    centroids = {}
    for h in (1, 2, 3):
        signal = np.maximum(chip(img, uv, h, h) - np.median(patch), 0)
        y, x = np.mgrid[-h:h+1, -h:h+1]
        centroids[str(2*h+1)] = uv + [np.average(x, weights=signal), np.average(y, weights=signal)]
    return dict(uv0=uv, dn=patch[4, 4], if_value=patch[4, 4]/32767,
                dn_if_unconverted=patch[5, 5], median9_dn=np.median(patch),
                second9_dn=np.sort(patch.ravel())[-2], brighter33=int((wide > patch[4, 4]).sum()),
                positive_centroids_uv0=centroids)


def shadow(img, uv):
    """Location of dark support only, never used as a hardware coordinate."""
    a = chip(img, uv, 24, 14)
    result = {}
    for frac in (0.20, 0.30, 0.40):
        labels, n = label(a < frac*np.median(a), np.ones((3, 3)))
        if not n:
            raise ValueError("no shadow component")
        y, x = np.where(labels == (np.bincount(labels.ravel())[1:].argmax()+1))
        pix = np.column_stack([x-24, y-14]) + np.rint(uv)
        result[str(frac)] = dict(n=len(x), mean_uv0=pix.mean(axis=0),
                                 lower_uv0=pix.min(axis=0), upper_uv0=pix.max(axis=0))
    return result


def landmark(pb, cams, imgs, terrain):
    cs = [cams[p] for p in PICKS]
    uv = np.array(list(PICKS.values())) - 1
    times = [c.et(c.project(ME)[1]) for c in cs]
    tides = [tide_light(pb, et) for et in times]
    tide = np.array([t["total_enu_m"] for t in tides])
    dbf = pb.geocentric(*DBF_LLR)
    transform = pb.sp.pxform("MOON_PA_DE421", pb.FRAME, times[0])
    report = dict(pa_to_me_error_m=np.linalg.norm(transform @ PA - ME),
                  pa_to_me_minus_table4_enu_m=(transform @ PA - ME) @ BASIS,
                  pa_to_me_radial_difference_m=np.linalg.norm(transform @ PA)-np.linalg.norm(ME),
                  transpose_error_m=np.linalg.norm(transform.T @ PA - ME),
                  pa_as_me_error_m=np.linalg.norm(PA-ME), dbf_minus_me_enu_m=(dbf-ME) @ BASIS,
                  table4_xyz_m=ME, table5_enu_m=PERMANENT, table4_height_m=np.linalg.norm(ME)-pb.R0,
                  tide_change_enu_m=tide[1]-tide[0], views={})
    for i, c in enumerate(cs):
        img = imgs[c.pid]
        out = spot(img, uv[i])
        out["utc_table4_line"] = pb.sp.et2utc(times[i], "ISOC", 6)
        out.update(tides[i])
        out["picks_minus_prediction_px"] = {}
        for name, target in [("table4", ME), ("dbf", dbf), ("static", ME + BASIS @ PERMANENT),
                             ("instant", ME + BASIS @ tide[i])]:
            out["picks_minus_prediction_px"][name] = uv[i] - c.project(target)
        out["project_dbf_minus_published_prediction_px"] = c.project(dbf) - uv[i] - DBF_OFFSETS[i]
        out["utc_observed_line"] = pb.sp.et2utc(c.et(uv[i, 1]), "ISOC", 6)
        panel = np.array([c.project(ME + BASIS @ (tide[i]+d-PANEL)) for d in PANEL_CORNERS])
        out["projected_panel_edge_px"] = np.linalg.norm(np.roll(panel, 1, axis=0)-panel, axis=1)
        out["eva_predictions_uv0"] = {}
        for name, offset in EVA.items():
            target = ME + BASIS @ (tide[i] + offset - PANEL)
            out["eva_predictions_uv0"][name] = c.project(target)
        ev = out["eva_predictions_uv0"]
        out["pse_center_distance_px"] = np.linalg.norm(np.subtract(ev["pse_cylinder"], ev["pse_base"]))
        lm = ev["pad_mean"]
        out["dark"] = shadow(img, lm)
        # Angular size experiment: project finite physical baselines at the array.
        out["one_m_east_north_up_px"] = [np.linalg.norm(np.subtract(c.project(ME+d), c.project(ME)))
                                        for d in BASIS.T]
        out["fixed_radius_observed_minus_instant_en_m"] = (
            (c.ray(*uv[i]).intercept(np.linalg.norm(ME + BASIS @ tide[i])) - ME) @ BASIS - tide[i])[:2]
        report["views"][c.pid] = out

    def intersect(obs):
        xyz, gap, angle = pb.triangulate(*(c.ray(*p) for c, p in zip(cs, obs)))
        lat, lon, r = pb.geographic(xyz)
        return dict(gap_m=gap, angle_deg=angle, enu_from_table4_m=(xyz-ME) @ BASIS,
                    lat=lat, lon=lon, radius_m=r, height_m=r-pb.R0,
                    minus_table4_m=r-np.linalg.norm(ME), minus_dbf_m=r-DBF_LLR[2],
                    minus_static_m=r-np.linalg.norm(ME + BASIS @ PERMANENT),
                    minus_instant_m=r-np.linalg.norm(ME + BASIS @ tide.mean(axis=0)),
                    dtm_m=terrain(lat, lon))

    report["peak"] = intersect(uv)
    # Central derivative of the intersection height at the observed UVs, m per pixel.
    dh = []
    for step in np.eye(4).reshape(4, 2, 2)*.01:
        dh.append((intersect(uv+step)["height_m"]-intersect(uv-step)["height_m"])/.02)
    report["height_gain_m_per_px"] = dh
    report["published_offset_linearized_height_minus_dbf_m"] = -DBF_OFFSETS.ravel() @ dh
    report["local_offset_linearized_height_minus_instant_m"] = np.ravel(
        [out["picks_minus_prediction_px"]["instant"] for out in report["views"].values()]) @ dh
    report["no_base_conversion"] = intersect(uv+1)
    report["aperture"] = {k: intersect([r["positive_centroids_uv0"][k] for r in report["views"].values()])
                          for k in ("3", "5", "7")}
    corners = [intersect(uv+np.array(dx).reshape(2, 2))["minus_instant_m"]
               for dx in product([-0.5, 0.5], repeat=4)]
    report["half_pixel_corner_range_m"] = [min(corners), max(corners)]
    report["dtm_at_instant_m"] = terrain(*pb.geographic(ME + BASIS @ tide.mean(axis=0))[:2])
    report["dtm_at_static_m"] = terrain(*pb.geographic(ME + BASIS @ PERMANENT)[:2])
    report["dtm_at_table4_m"] = terrain(*pb.geographic(ME)[:2])
    report["shadow_tip_shift_at_3m_m"] = 3*np.linalg.norm(
        tides[1]["shadow_en_per_m"]-tides[0]["shadow_en_per_m"])
    report["reference_enu_m"] = {name: offset-PANEL for name, offset in EVA.items()}
    return report
