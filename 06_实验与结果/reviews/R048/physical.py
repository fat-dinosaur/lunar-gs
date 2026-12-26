"""Cross-check hidden geometry and optical witness via segment scatter."""
import numpy as np
from rebuild import LEVELS, need, same


def scatter(h, material, shifts, noise):
    # Segment endpoints, including exterior boxes [-1.5,-0.5] and [32.5,33.5].
    cells = np.arange(33)[:, None]*35
    boxes = []
    for direction, shift in zip((-1, 1), shifts, strict=True):
        u = np.arange(-8, 41)*2048 + 16*(direction*h + shift) + 3072
        length = np.repeat(np.diff(u)//16, 16, axis=1)
        start = np.repeat(u[:, :-1], 16, axis=1) + length*(np.arange(768) % 16)
        need(length.min() >= 112 and length.max() <= 144, "fold/spacing")
        j, phase = np.divmod(start, 2048)
        first = np.minimum(2048-phase, length)
        area = np.zeros(33*35, np.int64)
        signal = np.zeros_like(area)
        for pos, count in ((j, first), (j+1, length-first)):
            use = (pos >= 0) & (pos < 35)
            ix = (pos + cells)[use]
            np.add.at(area, ix, count[use])
            np.add.at(signal, ix, (count*material)[use])
        need((area == 2048).all(), "incomplete footprint")
        boxes.append(signal.reshape(33, 35))
    boxes = np.stack(boxes)
    mixed = 6*boxes[..., 1:-1] + boxes[..., :-2] + boxes[..., 2:]
    codes = np.floor_divide(mixed + (noise+4)*2048, 16384).clip(0, 4096)
    need(abs(codes*16384-mixed).max() <= 16384, "code error")
    return codes, boxes[..., 1:-1]


def geometry(master, ordered):
    from paired_relief import _components
    lookup = {(g, s["level"]): k for k, (g, s) in ordered.items()}
    y, x = np.indices((33, 49))
    x -= 8
    result = {}
    for g in range(64):
        p, h, materials, shifts, noise, meta = _components(master, g)
        b, dx, dy = meta["plane_64"]
        same(p, b + dx*(x-16) + dy*(y-16), "extended plane")

        def radii(xy, square):
            a, b = x-xy[0], y-xy[1]
            return np.maximum(abs(a), abs(b)) if square else np.floor(np.hypot(a, b)).astype(np.int64)

        square = meta["shape"] == "square"
        r = radii(meta["center_xy"], square)
        u = radii(meta["satellite_xy"], not square)
        w, radius = meta["main_weight_64"], meta["radius_m"]
        same(h, w*np.maximum(0, radius-np.maximum(r, meta["cap_radius_m"])) +
             (14-w)*np.maximum(0, meta["satellite_radius_m"]-u), "relief")
        need(all(1 <= abs(s) <= 8 for s in shifts) and abs(noise).max() <= 4, "noise")
        same(materials[2], 2048 + (materials[0]-2048)//4, "weak material")
        need((materials[3] == 2048).all(), "null material")
        for i, level in enumerate(LEVELS):
            key = lookup[g, level]
            s = ordered[key][1]
            t = p + (1 if i % 2 else -1)*h
            need(abs(t).max() <= 256 and abs(np.diff(t)).max() <= 16, "terrain")
            same(s["truth_m"]*64, t[:, 8:41], "truth")
            need(s["metadata"] == dict(**meta, material=level.split("_")[0]), "metadata")
            material = materials[i//2]
            need(material.min() >= 0 and material.max() <= 4096, "radiance")
            codes, result[key] = scatter(t, material, shifts, noise)
            same(codes, s["codes"], "scatter " + key)
    return result


def scan_check(codes, box, maps, t):
    from certified_patch import scan
    from guarded_gs.inverse import box_bounds
    coarse, tight = box_bounds(codes)
    for lower, upper in (coarse, tight):
        need(((lower*2048 <= box) & (box <= upper*2048)).all(), "inverse containment")
    outer = scan(*tight, slopes=("-1/2", "1/2"), shift_m=("1/16", "1/16"),
                 gsd_m=1, slope="1/4", cap_m=4, linked=True)
    for k, a in zip(("lower", "upper"), outer.envelope_m(), strict=True):
        same(a, maps[k], "envelope")
    for row, heights in zip(outer.rows, t*256, strict=True):
        need(all(any(a <= value <= b for a, b in spans)
                 for spans, value in zip(row, heights, strict=True)), "truth in scan gap")
