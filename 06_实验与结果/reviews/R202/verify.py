"""Run from this folder with Python 3.12. Default is read-only."""
from argparse import ArgumentParser
from io import StringIO
import csv
from scene import HERE, A1, A2, norm, n, minus, D
from alias import certificate
from phase import summary, failures
from chains import evaluate


def checks():
    d = norm(minus(A1.a, A2.a)).bound(".787", ".788")
    v = norm(minus(A1.c, A2.c)).bound("1.26", "1.27")
    # FOV cutoff and numerical conditions used in the proof.
    (d*2*(-n(97**2)/2048).exp()).bound(".015", ".017")
    (n(1)/16*(-n(".5")).exp()).bound(0, ".038")
    (n(".038")*n("1.36")/(1-n(".038")*n("2.3"))).bound(0, ".058")
    # Difference of gradient terms gives an upper bound on the log-LS derivative.
    s, t = n(".9126"), n(".9582")
    derivative = n("1.36")/s+n("1.1")*n(".038")*n("1.36")/(s*t)
    derivative.bound(0, "1.6")
    (n("2.3")**2/(s*s)+n("1.1")**2/(t*t)).bound(0, 8)
    # Partial derivative bounds of the cosine difference.
    abs_a = lambda a: max(abs(a.lo), abs(a.hi))
    assert abs_a(A1.a[0]+A2.a[0]) < 25*D//1000
    return dict(disparity=d, coefficient=v)


def main():
    if not __debug__:
        raise RuntimeError("run without -O")
    parser = ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data = {"constants": checks(), **summary(), "phase_examples": failures(),
            "cost": evaluate(), **certificate()}
    buf = StringIO()
    out = csv.writer(buf, lineterminator="\n")
    out.writerow(("case", "stat", "lo_times_1e10", "hi_times_1e10"))
    for case, row in data.items():
        for key, val in row.items():
            out.writerow((case, key, *val.endpoints()))
    path = HERE/"bounds.csv"
    if args.write:
        path.write_text(buf.getvalue(), encoding="utf-8", newline="")
    assert path.read_text(encoding="utf-8") == buf.getvalue()
    print(len(data), "groups,", len(buf.getvalue().splitlines())-1, "intervals checked")


if __name__ == "__main__":
    main()
