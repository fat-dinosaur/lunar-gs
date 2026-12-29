"""R318. Recompute only published scales and geometric sensitivity. No data I/O."""
from datetime import datetime
from itertools import combinations
from math import acos, asin, atan, cos, degrees, dist, hypot, radians, sin, tan
import json


def direction(az, el):
    a, e = radians(az), radians(el)
    return cos(e)*cos(a), cos(e)*sin(a), sin(e)


def angle(a, b):
    dot = sum(x*y for x, y in zip(a, b, strict=True))
    return degrees(acos(max(-1., min(1., dot/hypot(*a)/hypot(*b)))))


def light_pair(a, b):
    sep = angle(a, b)
    return {"separation_deg": round(sep, 3),
            "unit_vector_distance": round(2*sin(radians(sep/2)), 4)}


def scale(f, base=None):
    # On axis, one metre object distance. The disparity example assumes parallel axes.
    result = {"f_nominal_px": round(f, 2),
              "mm_per_px_at_1m": round(1000/f, 4),
              "yaw_for_half_pixel_deg": round(degrees(atan(.5/f)), 5)}
    if base is not None:
        result["depth_derivative_mm_per_px_at_3m"] = round(1000*3**2/(f*base), 3)
    return result


def calculate():
    # NASA POLAR v1.4 Tables 1, 2, 4. Source positions only, in metres about the origin.
    lamps = ((1.422, -3.594, .583), (-4.109, .271, .591))
    lab = {"nominal": light_pair(direction(30, 8), direction(270, 8)),
           "survey_origin": light_pair(*lamps), "camera": scale(12/.00586, .30)}
    for radius in (1, 3):
        # From a lamp outside the ball of radius r, the half angle of the tangent cone is
        # asin(r / distance). Apply the reverse triangle inequality on the unit sphere.
        drift = sum(degrees(asin(radius/hypot(*s))) for s in lamps)
        lab[f"conditional_lower_deg_radius_{radius}m"] = round(angle(*lamps)-drift, 3)

    # Peng et al., Tables 3 and 4. Each row (azimuth, elevation, approximate phase).
    rows = [(-70.8, 17., 37.7), (-71.8, 16.2, 38.6), (-77.1, 11.4, 44.1)]
    yu = {"camera": scale(1189., .27)}
    for i, j in combinations(range(3), 2):
        a, b = rows[i], rows[j]
        v, w = direction(*a[:2]), direction(*b[:2])
        p = light_pair(v, w)
        if abs(dist(v, w)-p["unit_vector_distance"]) > .000051:
            raise ArithmeticError("direction check")
        p["abs_phase_delta_deg"] = round(abs(a[2]-b[2]), 1)
        yu[f"rows_{i+1}_{j+1}"] = p

    # Tyrrell et al., Fig. 6 caption. Nominal detector pitch from Maddock et al., Table 1.
    utc = [datetime.fromisoformat(f"2025-03-{day:02d}T{time}:00+00:00")
           for day, time in ((2, "17:46"), (3, "08:46"), (3, "21:47"))]
    bg = {"minutes": [int((utc[j]-utc[i]).total_seconds()/60) for i, j in ((0, 1), (1, 2), (0, 2))],
          "SFL1": scale(3.37/.00345), "SFL3": scale(5.4/.00345),
          "ideal_tip_shadow_displacement_lower_per_h": round(1/tan(radians(8))-1/tan(radians(15)), 3)}
    if bg["minutes"] != [900, 781, 1681] or not 8.2 < yu["rows_1_3"]["separation_deg"] < 8.4:
        raise ArithmeticError("source arithmetic")
    if lab["conditional_lower_deg_radius_3m"] <= yu["rows_1_3"]["separation_deg"]:
        raise ArithmeticError("check scene radius and units")
    # NASA 100 Lunar Days. Uniform, zero-declination reference ONLY, not an ephemeris.
    mean_rate = 360/(29.5306*24)
    ref = {"degrees_per_hour": round(mean_rate, 4),
           "BG_intervals_deg": [round(t*mean_rate/60, 2) for t in bg["minutes"]],
           "hours_for_POLAR_origin": round(angle(*lamps)/mean_rate, 1)}
    return {"POLAR": lab, "Yutu2": yu, "BlueGhost": bg, "uniform_sun_proxy": ref}


if __name__ == "__main__":
    print(json.dumps(calculate(), indent=2))
