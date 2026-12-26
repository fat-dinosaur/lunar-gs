"""Post-hoc, replayable extremizers of the declared outer sets. No truth fields."""
from develop import (T, F, CENTERS, HERE, generate, np, outer, peak_bytes, perf_counter, require,
                     sys, sha256, read)
import json
from shape_continuum import estimate_codes
from audit import replay


def make(codes, z, family):
    start = perf_counter()
    out = estimate_codes(codes, z, family=family)
    elapsed = perf_counter()-start
    v = np.int64((out.height_m-z)*T)
    candidates = [(F(sign*read(v, k), cap*216), sign, k)
                  for (sign, k), cap in out.support.branches.items() if cap]
    ratio, sign, k = min(candidates)
    require(ratio == out.guaranteed_fraction, "ratio")
    lo, hi = outer(codes).envelope_m()
    _, upper = replay(np.int64(z*T), np.int64(lo*T), np.int64(hi*T), family, sign)[k]
    x, y = CENTERS[k]
    f = np.zeros((33, 33), dtype=np.int64)
    f[y-13:y+14, x-13:x+14] = upper.reshape(27, 27)
    truth = z+sign*f/T
    require((lo <= truth) & (truth <= hi), "box")
    radius = np.maximum(abs(np.arange(33)-x)[None, :], abs(np.arange(33)-y)[:, None])
    require(f[radius >= 13] == 0, "support")
    for axis in (0, 1):
        step = np.diff(f, axis=axis)
        require(abs(step) <= 14*(T//64), "slope")
        direction = np.sign(np.diff(abs(np.arange(33)-(x if axis else y))))
        require(step*(direction if axis else direction[:, None]) <= 4*(T//64), "rise")
    block = f[y-13:y+14, x-13:x+14]
    r = radius[y-13:y+14, x-13:x+14]
    tol = 24 if family == "trend" else np.clip(4*(9-r), 8, 24)
    for j in range(4):
        m = np.rot90(block, j)
        for t in (m, m.T):
            require(abs(t-block) <= tol*(T//64), "symmetries")
    unit = T//256
    require((v % unit == 0) & (f % unit == 0), "witness scale")
    a, b = sign*read(v, k)//(216*unit), read(f, k)//(216*unit)
    require(F(a, b) == ratio, "attainment")
    return dict(family=family, center_xy=[x, y], sign=sign, ratio=str(ratio),
                disk_move_sum_256=a, disk_amplitude_sum_256=b, amplitude_256=(f//unit).tolist(),
                prediction_sha256=sha256(out.height_m.astype("<f8").tobytes()).hexdigest()), elapsed


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["--record"]), "usage: witness.py [--record]")
    cases = [(0, 3, "trend"), (3, 2, "trend"), (3, 3, "trend"), (3, 2, "soft")]
    items = []
    for group, index, family in cases:
        s = generate(bytes(range(32)), group)[index]
        item, elapsed = make(s["codes"], s["initial_m"], family)
        item.update(group=group, scene_index=index)
        print(group, index, family, item["center_xy"], item["ratio"], item["disk_move_sum_256"],
              item["disk_amplitude_sum_256"], round(elapsed*1000, 2), "ms incl scan")
        items.append(item)
    require(peak_bytes() <= 800_000_000, "memory")
    path = HERE/"witnesses.json"
    body = (json.dumps(items, sort_keys=True, separators=(",", ":"))+"\n").encode()
    if sys.argv[1:]:
        with path.open("xb") as file:
            file.write(body)
    else:
        require(body == path.read_bytes(), "witness replay")
