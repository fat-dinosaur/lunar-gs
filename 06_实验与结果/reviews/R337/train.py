"""R337. CPU experiment. No fitting from disk. Recompute with --check or export with --write."""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ellipsoid import (ARMS, GRID, HERE, LIMIT, MASK, SNAP, field, np,
                       require, scene, step, t, tensor)


def diff(x):
    a = x.view(96, 128)
    return float(a[MASK["core"]].mean()-a[MASK["rim"]].mean())


def score(m, z, state, error, truth):
    real = tensor(scene.surface(*GRID, truth))
    delta = z.view(96, 128)-real
    loc = MASK["local"]
    crop = np.s_[26:70, 58:102]
    dep, weight = m.read(z, state)
    use = weight >= .1
    reg = [(tensor(MASK[k][crop]).bool() & use) for k in ("core", "rim", "local")]
    cov = [float(a.sum())/MASK[k].sum() for a, k in zip(reg, ("core", "rim", "local"))]
    require(min(cov) >= .9, "coverage")
    resid = dep-real[crop]
    signed = diff(delta)
    signed_read = float(resid[reg[0]].mean()-resid[reg[1]].mean())
    mse = error.square().view(2, -1).mean(1)
    require(bool(t.isfinite(mse).all()), "MSE")
    return dict(signed=signed, e=abs(signed), mae=float(delta[loc].abs().mean()),
                read_signed=signed_read, read_e=abs(signed_read),
                read_mae=float(resid[reg[2]].abs().mean()), min_valid=min(cov),
                mse_L=float(mse[0]), mse_R=float(mse[1]), mse=float(mse.mean()),
                at_cap=int(((z-m.z0).abs() >= LIMIT-1e-12).sum()))


def different(old, new):
    # Relative order only on IDs active in both, not entrants or leavers.
    on1, p1 = old
    on2, p2 = new
    same = on1 & on2
    n = same.sum(1)
    def shared(order):
        return order[same.gather(1, order)]
    x = shared(p1) != shared(p2)
    rows = t.repeat_interleave(t.arange(len(n)), n)
    changed = int(t.bincount(rows[x], minlength=len(n)).count_nonzero())
    return changed, int((on1 != on2).any(1).sum())


def initial(m, labels):
    z = m.z0.clone().requires_grad_()
    s = m.state(z)
    template = tensor(scene.surface(*GRID, 1.)-30.).flatten()
    for arms in (("C", "R", "P", "F2", "F1", "F3"), ("HC", "HP", "HF2")):
        ref = m.order(s, arms[0])
        fixed = (m.compose(s, ref)[0]-m.target).detach()
        for arm in arms:
            o = m.order(s, arm)
            image, w = m.compose(s, o)
            error = image-m.target
            g, = t.autograd.grad(error.square().mean(), z, retain_graph=True)
            h, = t.autograd.grad(image, z, 2*fixed/fixed.numel(), retain_graph=True)
            k = int(arm[-1]) if arm[-1].isdigit() else 2
            miss = s[-1]
            changes, setdiff = different(ref, o)
            require(not setdiff, "inconsistent support")
            yield dict(**labels, arm=arm, n=int(o[0].sum()),
                       miss=int((o[0] & (miss > k*k)).sum()),
                       near_tangent=int((o[0] & ((miss-k*k).abs() <= .01)).sum()),
                       flips=changes, min_weight=float(w.detach().sum(1).min()),
                       mse=float(error.detach().square().mean()),
                       descent=-float(g @ template), frozen_descent=-float(h @ template),
                       center_descent=-diff(g), frozen_center_descent=-diff(h),
                       gradient_norm=float(g.norm()), fixed_norm=float(h.norm()))


def fit(m, arm):
    z = m.z0.clone()
    mom, var = t.zeros_like(z), t.zeros_like(z)
    for it in range(41):
        z.requires_grad_(True)
        im, state, order, coeff = m.render(z, arm)
        error = im-m.target
        if it == 0:
            start = order
        if it in SNAP:
            with t.no_grad():
                row = dict(step=it)
                row["reordered"], row["set_changed"] = different(start, order)
                row["participations"] = int(order[0].sum())
                row["min_weight"] = float(coeff.sum(1).min())
                require(row["min_weight"] > 0., "empty pixel")
            yield row, z.detach(), tuple(x.detach() for x in state), error.detach()
        if it != 40:
            grad, = t.autograd.grad(error.square().mean(), z)
            with t.no_grad():
                z = step(z, m.z0, grad, mom, var, it+1)
                require(bool(t.isfinite(z).all()), "nonfinite update")


def export(name, rows, write):
    def value(x):
        return format(x, ".13g") if isinstance(x, float) else str(x)
    records = [{k: value(v) for k, v in r.items()} for r in rows]
    path = HERE/name
    if write:
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    else:
        with path.open(encoding="utf-8", newline="") as stream:
            require(list(csv.DictReader(stream)) == records, f"replay mismatch {name}")
    print(name, len(records), flush=True)


def main():
    p = argparse.ArgumentParser()
    request = p.add_mutually_exclusive_group(required=True)
    request.add_argument("--check", action="store_true")
    request.add_argument("--write", action="store_true")
    args = p.parse_args()
    if args.write:
        require(not any((HERE/f).exists() for f in ("initial.csv", "trace.csv")), "files exist")
    traces, starts = [], []
    for seed in range(41001, 41005):
        for truth in (0., 1.2):
            for bias in (-.6, 0., .6):
                labels = dict(seed=seed, truth=truth, bias=bias)
                m = field(seed, truth, bias)
                starts.extend(initial(m, labels))
                for arm in ARMS:
                    for row, z, state, error in fit(m, arm):
                        with t.no_grad():
                            quality = score(m, z, state, error, truth)
                        traces.append(dict(**labels, arm=arm, **row, **quality))
                print("completed", labels, len(traces), flush=True)
    export("initial.csv", starts, args.write)
    export("trace.csv", traces, args.write)


if __name__ == "__main__":
    main()
