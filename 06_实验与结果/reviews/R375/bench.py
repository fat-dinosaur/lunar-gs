"""Single-thread CPU, synthetic inputs. Prints medians, not a pass condition."""
import sys
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'05_算法代码'/'ellipsoid_gs'))
from raybox77 import raybox


def batch(data, mode, repeats):
    start = perf_counter()
    for _ in range(repeats):
        out = raybox(*data, mode=mode)
    assert out.outer is not None
    return (perf_counter()-start)*1000/repeats


def main():
    rng = Random(375)
    print("python", sys.version.split()[0], "median ms per ray with both extrema")
    for n in (8, 32, 128, 512, 2048, 8192):
        basic = [[rng.randrange(1024) for _ in range(n)] for _ in range(4)]
        data = ([10+x/1024 for x in basic[0]], [11+x/1024 for x in basic[1]],
                [x/4096 for x in basic[2]], [.25+x/4096 for x in basic[3]])
        for mode in ("float", "exact"):
            if mode == "exact" and n > 512:
                continue
            repeats = max(1, (512 if mode == "float" else 64)//n)
            batch(data, mode, 1)
            times = [batch(data, mode, repeats) for _ in range(3)]
            if mode == "exact":
                hit = raybox(*data).minimum.D
                note = "maxbits "+str(max(hit.numerator.bit_length(), hit.denominator.bit_length()))
            else:
                note = ""
            print("dyadic", n, mode, "%.5f" % median(times), note)
    for n in (8, 32, 128):
        x = [rng.random()+10 for _ in range(n)]
        y = [u+.1 for u in x]
        data = (x, y, [rng.random()/4 for _ in x], [rng.random()/4+.25 for _ in x])
        a = raybox(*data)
        b = raybox(*data, mode="float")
        assert b.outer[0] <= a.outer[0] <= a.outer[1] <= b.outer[1]
        for mode in ("float", "exact"):
            print("binary64", n, mode, "%.5f" % median(batch(data, mode, 1) for _ in range(3)))
    print("OK")


if __name__ == "__main__":
    main()
