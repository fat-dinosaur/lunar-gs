"""Post hoc split of the first update only. No new optimization or parameter selection."""
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import different, export
from ellipsoid import field, t, require, step, HERE


def decompose(m, arm):
    z0 = m.z0.clone().requires_grad_()
    im, s, old, _ = m.render(z0, arm)
    loss = (im-m.target).square().mean()
    grad, = t.autograd.grad(loss, z0)
    base = float(loss.detach())
    with t.no_grad():
        z1 = step(z0, m.z0, grad, t.zeros_like(z0), t.zeros_like(z0), 1)
        for frac in (1., 1/8, 1/64):
            z = z0+frac*(z1-z0)
            now = m.state(z)
            old_support = (now[0], old[0], *now[2:])
            perm = m.order(old_support, arm)
            new = m.order(now, arm)
            def mse(o):
                return float((m.compose(now, o)[0]-m.target).square().mean())
            cont = mse(old)
            sorted_loss = mse(perm)
            actual = mse(new)
            swaps, _ = different(old, perm)
            _, entry = different(old, new)
            yield dict(arm=arm, fraction=frac, start=base,
                       linear=float(grad @ (z-z0)), weight=cont-base,
                       sorting=sorted_loss-cont, threshold=actual-sorted_loss,
                       delta=actual-base, end=actual, swaps=swaps, entry=entry)


def main():
    with (HERE/"trace.csv").open(encoding="utf-8", newline="") as f:
        saved = {(int(r["seed"]), float(r["truth"]), float(r["bias"]), r["arm"], int(r["step"])):
                 float(r["mse"]) for r in csv.DictReader(f)}
    rows = []
    for seed in range(41001, 41005):
        for truth in (0., 1.2):
            for bias in (-.6, 0., .6):
                m = field(seed, truth, bias)
                for arm in ("C", "P", "F2"):
                    for r in decompose(m, arm):
                        if r["fraction"] == 1:
                            for it, k in enumerate(("start", "end")):
                                require(abs(saved[seed, truth, bias, arm, it]-r[k]) < 1e-13, "first step")
                        rows.append(dict(seed=seed, truth=truth, bias=bias, **r))
    require(sys.argv[1:] in (["--write"], ["--check"]), "use --write or --check")
    export("events.csv", rows, sys.argv[1] == "--write")


if __name__ == "__main__":
    main()
