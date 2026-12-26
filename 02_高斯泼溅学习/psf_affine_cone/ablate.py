"""Post-plan diagnostic. Allow arbitrary b but keep one gain per window."""
from experiment import STRONG, development, json
import psf_affine_cone as a


def arbitrary_zero(cell):
    return a._closure(cell[:, :-1]) is not None


def ablation():
    rows = []
    for level, _, d, e, y, z in development():
        if level not in STRONG:
            continue
        loose, spec = a._setup(y, z, e)
        main = a._intersection(loose, a._hull(spec, a._joint))
        # Remove the last (prior) column from every cut and render it inert
        # in the inexpensive scalar prefilter. No other numeric changes.
        spec[0][:, :2, -1] = -(1 << 45)
        spec[0][:, 2:, -1] = 1 << 45
        lo, hi = a._intersection(loose, a._hull(spec, arbitrary_zero))
        rows.append((hi-lo, int(lo > 0 or hi < 0), int(not lo <= d <= hi),
                     int(main[0] < lo or main[1] > hi)))
    width, sign, misses, wider = zip(*rows)
    return dict(n=len(rows), width=sum(width)/len(rows), directions=sum(sign),
                misses=sum(misses), main_extends_outside=sum(wider))


if __name__ == "__main__":
    print(json.dumps(ablation(), sort_keys=True, indent=2))
