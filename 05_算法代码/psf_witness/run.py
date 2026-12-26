"""Reproduce the registered deterministic cases and replay complete certificates."""
import json
from pathlib import Path
import sys
from time import perf_counter

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from psf_witness import bracket, certify
from psf_witness.examples import example
from psf_witness.proof import inputs, check_piece

HERE = Path(__file__).resolve().parent
CASES = [(name, 4) for name in ("sine", "mix", "step", "binary", "flat")]+[("sine", 8)]


def peak_mb():
    if sys.platform == "win32":
        from psutil import Process
        return Process().memory_info().peak_wset/1.e6
    from resource import getrusage, RUSAGE_SELF
    return getrusage(RUSAGE_SELF).ru_maxrss*(1 if sys.platform == "darwin" else 1024)/1.e6


def report(names, exponents, path, save=False):
    records = []
    for name, m in names:
        for k in exponents:
            y, z, truth = example(name, m)
            eps = 2.**-k if k else 0.
            t = perf_counter()
            proof = certify(y, z, eps)
            mid = perf_counter()
            q = bracket(y, z, eps, proof)
            after = perf_counter()
            if q["outer"] is None or not q["outer"][0] <= truth <= q["outer"][1]:
                raise AssertionError("manufactured injection not covered by outer")
            hit = any(l <= truth <= h for l, h in q["inner"])
            args = inputs(y, z, eps)
            errors = [float(check_piece(*args, f)[2]) for f in proof["pieces"]]
            print(f"{name:6s} {m} {k:2d} {q['inside']:.9f} {q['outside']:.9f} "
                  f"{q['gap']:.9f} {hit!s:5s} {len(errors)} {proof['lp_calls']:2d} "
                  f"{mid-t:.3f} {after-mid:.3f} {peak_mb():.1f} MB", flush=True)
            if peak_mb() > 600:
                raise MemoryError("working set budget")
            records.append(dict(name=name, m=m, eps=eps, y=y, z=z, injected=truth,
                                hit=hit, proof=proof, bounds=q, piece_upper_magnitudes=errors))
    body = json.dumps(records, ensure_ascii=False, allow_nan=False, separators=(",", ":"))+"\n"
    if save:
        with path.open("x", encoding="utf-8", newline="") as f:
            f.write(body)
    if body != path.read_text(encoding="utf8"):
        raise AssertionError("replay changed on this environment")
    print("verified", path.name, len(body.encode()), "bytes")


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--record"]):
        raise SystemExit("run without arguments to verify")
    report(CASES, (10, 28), HERE/"baseline.json", bool(sys.argv[1:]))
