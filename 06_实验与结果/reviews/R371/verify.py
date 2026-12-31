"""R371 的回归核验。保留外方未通过的预报，断言只保护可复算性。"""

import runpy
from itertools import product
from pathlib import Path

import numpy as np


def repeated(m, shift, eps):
    # 在两个眼的真位置附近，各取两个 3×3 窗。d0 在相对坐标中抵消。
    sse = 0
    for eye, n in product((0, 1), repeat=2):
        row = []
        for x, y in product((-1, 0, 1), repeat=2):
            cells = []
            for j in range(3):
                dx = 5*n+x - (5*j + m - eye*(5*shift+eps))
                if dx*dx+y*y <= 4:
                    cells.append((j, -0.5*(dx*dx+y*y)))
            (label, value), = cells
            assert label == n + eye*shift
            row.append(value+0.5*(x*x+y*y))
        delta = np.array(row)-np.mean(row)
        sse += delta @ delta
    assert abs(sse - 12*(m*m + (m-eps)**2)) < 1e-12
    return sse


def main():
    if not __debug__:
        raise RuntimeError("核算要求启用断言")
    api = runpy.run_path(str(Path(__file__).with_name("transport.py")))
    rows, observed = api["results"]()
    expected = [6.825873632775076, 0.2753830713074432,
                6.57877688379068, 0.10815058140644057, 3.056720133493542,
                19.87319120116107, 12.000000002358183, 2.663593443467168e-5,
                19.1603161555489, 1.2600326142454789e-8]
    error = np.max(np.abs(observed-expected))
    assert error < 1e-8
    u, _, v, slope, width, one, multi, env, pure, sine = observed
    drop = 1 - abs((v-6)/(u-6))
    assert abs(u-6) > 0.8 and abs(v-6) > 0.5 and drop < 0.60
    assert abs(slope) >= 0.05 and width < 5
    assert abs(rows[14, True, False][0]-6) < 0.20
    assert abs(one-12) > 5 and abs(multi-12) < 0.15
    assert abs(pure-12) > 5 and sine*100 < env < 1e-4
    print(f"max difference {error:.3g}, observed drop {100*drop:.6f}%")
    for k in (0, 1):
        assert repeated(0, k, 0) == 0
        assert repeated(1/8, k, -1/8) > 0
    print("two distinct exact minima, equal local information")


if __name__ == "__main__":
    main()
