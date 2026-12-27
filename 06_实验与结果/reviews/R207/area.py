"""R207. Certify positive-area paired kernels by inclusion, without exact cycle roots."""
from pathlib import Path
import json
from directed import (I, S, add, mul, dot, norm, slope, unit, require, show,
                      hull, SUN, VIEW, D, MID, E, A, basics)
from rings import NEW, PERP, HALF, word, solve, projected

SHIFT = I("-.0000031")
CAM = add(MID, mul(SHIFT, E))
V = unit(*CAM, 1)
AXES = projected(CAM)
STARTS = (
    (1, 0, 1, "-29.21", "-29.16"),
    (1, 0, -1, "34.64", "34.69"),
    (0, -1, 1, "-34.69", "-34.64"),
    (0, -1, -1, "29.16", "29.21"),
    (1, -1, 1, "-43.18", "-42.76"),
    (1, -1, -1, "42.11", "42.53"),
)


def response(u, z, coefficient, idx):
    """Per-template bounds for normalized photometry and log(old ray derivative)."""
    pe = -(u+AXES[0]*z)*z/1024
    pn = -(PERP+AXES[1]*z)*z/1024
    p = pe, pn
    jac = 1+coefficient*pe/(1-dot(p, AXES))

    def g(v):
        return 1-dot(projected(slope(v)), p)
    la = g(NEW)/g(SUN[idx])
    ls = la*D[idx]/(NEW[2]+V[2])*g(add(SUN[idx], VIEW[idx]))/g(add(NEW, V))
    return hull(la.log(), ls.log()), jac.log()


def sweep(h, l, start, steps, bounds=False, details=None):
    u = start
    rays = [u]
    high = low = jac = I(0)
    for direction in steps:
        idx = (direction+1)//2
        coefficient = direction*HALF+SHIFT
        zh = solve(u, CAM, h, PERP)
        q = u+coefficient*zh
        zl = solve(q, A[idx], l, PERP)
        v = q-coefficient*zl
        if bounds:
            gh, jh = response(u, zh, coefficient, idx)
            gl, jl = response(v, zl, coefficient, idx)
            high, low, jac = high+gh, low+gl, jac+jh-jl
            if details is not None:
                details.append((idx, u, q, gh, gl))
        rays.extend([q, v])
        u = v
    return u, high, low, jac, rays


def certify(h, l, side, left, right):
    steps = word(h, l, side)
    n = len(steps)
    disp = [sweep(h, l, I(x), steps)[0]-I(x) for x in (left, right)]
    require((side*disp[0]).hi < 0 < (side*disp[1]).lo,
            ("inclusion", h, l, side, [x.ends() for x in disp]))
    _, high, low, jac, rays = sweep(h, l, I.box(left, right), steps, True)
    width = max(x.hi-x.lo for x in rays)
    require(width < I(".99").lo and max(x.abs().hi for x in rays) < 45*S,
            ("support", show(width)))
    charge = max(0, (side*jac).hi)
    bh = side*high/n
    bl = (side*low+I.raw(charge, charge))/n
    require((bh-bl).lo > I(".04").hi, ("contrast", h, l, side, (bh-bl).ends()))
    return dict(templates=[h, l], side=side, start=[left, right], length=n,
                old_counts=[steps.count(-1), steps.count(1)],
                endpoint_displacement_m=[x.ends() for x in disp],
                log_final_derivative=jac.ends(), penalty_upper=show((I.raw(charge, charge)/n).hi),
                H_signed_lower=show(bh.lo), L_signed_upper_including_penalty=show(bl.hi),
                axial_range_m=hull(*rays).ends(), max_axial_width_m=show(width))


def certificate():
    basics()
    require(norm(CAM).hi < I(".013").lo and NEW[2].lo > I(".35").hi, "visibility")
    zones = [certify(*row) for row in STARTS]
    decisions = []
    for w, e in zip(zones[::2], zones[1::2], strict=True):
        require(w["templates"] == e["templates"] and w["length"] == e["length"], "pair")
        bh = sum(I(x["H_signed_lower"]) for x in (w, e))
        bl = sum(I(x["L_signed_upper_including_penalty"]) for x in (w, e))
        cutoff = (bh+bl)/2
        require((bh-I(".04")).lo > cutoff.hi > (bl+I(".04")).hi, "threshold")
        decisions.append(dict(templates=w["templates"], high_lower=show(bh.lo),
                              low_upper=show(bl.hi), threshold=show(cutoff.hi),
                              gap_lower=show((bh-bl).lo)))
    return dict(a3=[x.ends() for x in CAM], sun3=[x.ends() for x in NEW],
                transverse_m=PERP.ends(), old_plus_new_readings=2*sum(x["length"] for x in zones),
                decisions=decisions, zones=zones)


if __name__ == "__main__":
    result = json.dumps(certificate(), indent=2, sort_keys=True)+"\n"
    target = Path(__file__).with_suffix(".json")
    if target.exists():
        require(target.read_text(encoding="ascii") == result, "check archived area")
    print(result, end="")
