"""Check the extension of all 21 R274 witnesses to closed integer squares."""
import json
from pathlib import Path
from runpy import run_path
import sys

root = Path(__file__).resolve().parent
base = run_path(str(root / "verify.py"))
model, need, fmt = (base[k] for k in ("model", "need", "fmt"))


def square(k, record):
    e, u, H, L, worlds, first, d = model(k)
    N = record["last"]

    def extend(row, i):
        return row[0] + i*(row[1]-row[0])

    def q(i):
        return tuple(extend(row, i) for row in worlds)

    def old(i, j):
        return extend(first, i)+j*d

    def difference(i):
        _, hi, lo = q(i)
        return 2*hi*lo-(hi-lo)

    need(N >= 3 and d > 0 and first[1] > first[0], "box slope")
    need(all(v[1] > v[0] > 0 for v in worlds), "truth slopes")
    need(difference(2) == 0 and difference(3) > 0, "discrete convexity")
    need(q(2)[2] <= q(2)[0] == q(2)[1] and q(N)[2] < q(N)[0] < q(N)[1], "order")
    lo = min(*q(0), old(0, 0))
    hi = max(*q(N), old(N, N))
    need(lo == L[0] and hi/lo == 1+N*((1+2*e)*u+2*e), "joint box")
    if N <= 40:
        for i in range(N+1):
            truth = q(i)
            center = (1/min(truth)+1/max(truth))/2
            for j in range(N+1):
                b = old(i, j)
                need(lo <= b <= hi and 1/hi <= center <= 1/lo, "full square box")
                for v in truth:
                    need(lo <= v <= hi and abs(center-1/v) <= 1, "full width")
                    need((center-1/v)**2 <= (1/b-1/v)**2+1, "protection")
    return dict(k=k, last=N, direct=N <= 40, kappa_upper=fmt(hi/lo, upper=True),
                R_lower=record["R_lower"], gap3_over_e2=fmt(difference(3)/e**2))


def run():
    cases = base["run"]()["cases"]
    return {name: [square(item["k"], item) for item in batch] for name, batch in cases.items()}


if __name__ == "__main__":
    path = root / "squares.json"
    text = json.dumps(run(), sort_keys=True, indent=2)+"\n"
    if sys.argv[1:] == ["--create"]:
        with path.open("x", encoding="ascii", newline="\n") as f:
            f.write(text)
    elif sys.argv[1:]:
        raise SystemExit("use --create once or no arguments to verify")
    need(path.read_text(encoding="ascii")==text, "square archive mismatch")
    print("R274: 21 extensions to full squares verified")
