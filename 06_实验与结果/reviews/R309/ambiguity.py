"""Arithmetic checks of a counterexample, no scene rendering or image inputs."""
from fractions import Fraction
from math import exp


def check():
    # A horizontal half-lattice displacement shifts a 12-level sawtooth.
    # A value of one in these units means a gray step of 0.08.
    for h in (3, 13):
        q = 16 - h
        assert abs(q-h) == 10
        for sense in (1, -1):
            for label2 in range(4, 29):
                delta2 = sense * (label2 - 2*h)
                if not delta2:
                    continue
                for level in range(12):
                    j = 2*level + delta2
                    lo, hi = (j//2) % 12, ((j+1)//2) % 12
                    assert abs(2*level-lo-hi) >= 1
            for du in (-1, 0, 1):
                shift = (6 + sense*(h-q) + du) % 12
                assert min(shift, 12-shift) >= (4 if du == 0 else 3)
        for parity in (0, 1):
            for s in (1, -1):
                for d in (h, q):
                    screen2 = 2*parity + s*(2*d-27)
                    assert (screen2 % 4 == 1) == (s == (-1 if parity == 0 else 1))
    assert 6.e-4 + .003 < .004
    neighbor = 6*exp(-.5*(.232/.055)**2)
    transition = .012 + .043*(exp(-.072/.05) + exp(-.312/.05))/2
    upper = .008 + .16*neighbor + transition
    lower = .032/(1+neighbor)
    assert upper < .026 < .0319 < lower
    count = 48*68
    assert count * Fraction(2, 100) // 10 == 6
    print("cross-row weight bound", neighbor, "correct upper", upper, "other lower", lower)
    print("worst integer correction count", 6, "of", count)


if __name__ == "__main__":
    check()
