"""Physical thickness for the same fixed-centre synthetic code bins."""
from fractions import Fraction as F
from itertools import product
from math import sqrt
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify import row_data, check_block
from profile80 import thickness, transform


def var(a, k, b, d):
    return (b-k*k/a)*(5/d)**2


def verify():
    print("d bits sigma_true [4min 4max] [12min 12max], metres")
    gap = F(0)
    delta = F(0)
    for d, bits in product(map(F, (10, 40, 200)), (8, 10, 12, 16)):
        truth = F(75)/d**2
        result = []
        for span in ((2,), (1, 2, 3)):
            raw = row_data(d, (4, 2, 4), bits, span)
            bounds = []
            for inner in (False, True):
                band = transform(raw, inner=inner)
                a = thickness(band, d/2, -d/2, 5*d, 1, 10)
                assert a.infimum <= truth <= a.sup_upper
                assert a.infimum <= a.sup_lower <= a.sup_upper
                if a.min_block is not None:
                    check_block(a.min_block, d, band)
                    assert var(*a.min_block, d) == a.infimum > 0
                else:
                    assert a.infimum == 0
                check_block(a.near_max_block, d, band)
                assert var(*a.near_max_block, d) == a.sup_lower
                gap = max(gap, a.sup_upper-a.sup_lower)
                bounds.append(a)
            out, inside = bounds
            assert inside.infimum >= out.infimum and inside.sup_lower <= out.sup_upper
            if bool(inside.infimum) != bool(out.infimum):
                codes = [int((l+u)*(2**bits-1)/2) for _, _, l, u in raw]
                assert (d, bits, span) == (200, 8, (2,))
                assert codes == [154, 155, 155, 154]
                assert 0 < inside.infimum < F(3, 10**20)
                print("open endpoint", d, bits, span, "inner floor m^2", float(inside.infimum),
                      "codes", codes)
            delta = max(delta, inside.infimum-out.infimum, out.sup_upper-inside.sup_lower)
            result.append(out)
        four, full = result
        assert four.infimum <= full.infimum and full.sup_lower <= four.sup_upper
        if (d, bits) == (200, 8):
            assert not four.infimum and full.infimum > 0
        print(d, bits, *(f"{sqrt(v):.9f}" for v in (truth, four.infimum, four.sup_upper,
                                                      full.infimum, full.sup_upper)))
    print("max sup bracket m^2", float(gap), "max inner-outer m^2", float(delta))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    verify()
    print("OK")
