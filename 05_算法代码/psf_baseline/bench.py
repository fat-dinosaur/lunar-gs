"""Single-thread warm estimate on three small subsets, not the E017 grid."""
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "positive_splat")]
from psf_baseline import fit, METHODS
from camera import Camera, lattice, PHASE


def main():
    total = 0.
    for method in METHODS:
        samples = []
        for surface, angle, motion, h in [(1, 2, 2, .5), (0, 0, 0, .125), (2, 1, 1, .5)]:
            cam = Camera(surface, angle, motion)
            data = cam.project(lattice(h))[:2]
            for phase in PHASE:
                q = cam.project(h * np.array(phase))[0]
                for area in (False, True):
                    start = time.perf_counter()
                    fit(*data, q, h, area=area, method=method)
                    samples.append(time.perf_counter() - start)
        total += 2160 * np.mean(samples)
        print(method, len(samples), "mean ms", round(1.e3 * np.mean(samples), 3))
    print("Projected seconds for 2 methods x 2160 requests", round(total, 2))


if __name__ == "__main__":
    main()
