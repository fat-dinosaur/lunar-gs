"""Numerical unit checks and consistency tests, independent of outcome thresholds."""
import argparse
import csv
from collections import defaultdict
import json
import math
from pathlib import Path

from experiment import (ANGLES, ARMS, CORE, FREEZE, GSD, HERE, N, PINS, PROBES, STEPS,
                        Case, digest, np, pair_loss, pinned, ramp, smooth, torch)


def plane_checks(splat):
    y = ramp(torch.float64)
    z = torch.full((N, N), 1.25, dtype=torch.float64, requires_grad=True)
    gain = 2 * .004 * math.tan(math.radians(16))
    loss = pair_loss(y, z)
    grad, = torch.autograd.grad(loss, z)
    np.testing.assert_allclose(loss.item(), (gain * 1.25)**2, rtol=1e-11)
    np.testing.assert_allclose(grad[CORE], 2 * gain**2 * 1.25 / 48**2, rtol=1e-11)
    assert grad.count_nonzero() == 48**2
    assert pair_loss(y, z * 0).item() == 0
    # A raised plane has a rightward shift in the negative view.
    shifted = y + torch.tensor([.004 * 1.25 * math.tan(math.radians(a))
                                for a in ANGLES], dtype=y.dtype)[:, None, None]
    assert pair_loss(shifted, z) < 1e-29
    assert pair_loss(shifted, -z) > loss * 3.99
    reverse = pair_loss(shifted.flip(0), z * .8, ANGLES[::-1])
    assert reverse == pair_loss(shifted, z * .8)
    u0 = [splat._project(0., 1., a, 0.)[0] for a in ANGLES]
    np.testing.assert_allclose(u0, [math.sin(math.radians(16)), -math.sin(math.radians(16))])
    return loss.item()


def local_checks(splat):
    # A single pixel in the interior of an analytic sloping plane. Each
    # candidate has distinct depth. Move only the central source infinitesimally.
    device = torch.device("cpu")
    st, = splat._strips(7, 8, 7, device)
    y, x = torch.meshgrid(torch.arange(7), torch.arange(8), indexing="ij")
    z = .041 * y.double() + .023 * x.double()
    g = -.7 + .1 * x.double() + .05 * y.double()
    o = torch.full_like(z, .85)
    i, j = 3, 4
    params = tuple(p.requires_grad_() for p in (z, g, o))
    a, bg = 16., .17

    def pixel(p):
        return splat._render(p, st, a, bg)[i, j]

    value = pixel(params)
    grads = torch.autograd.grad(value, params)
    auto = np.array([v[i, j].item() for v in grads])
    finite = []
    with torch.no_grad():
        eps = 1e-5
        for k in range(3):
            plus, minus = [p.clone() for p in params], [p.clone() for p in params]
            plus[k][i, j] += eps
            minus[k][i, j] -= eps
            finite.append(((pixel(plus)-pixel(minus))/(2*eps)).item())
        # Independent front and back composites in row-major source order.
        u, near, var = splat._project(x.float()-3.5, z, a, 3.5)
        alpha = .995 * o.sigmoid() * torch.exp(-.5 * ((j-u)**2 / var))
        alpha *= torch.exp(-.5 * ((y.float()-i)/.45)**2)
        alpha[(abs(y-i) > 2) | (abs(j-u) > 2.5)] = 0.
        trans = (1 - alpha[near > near[i, j]]).prod()
        behind = torch.tensor(bg, dtype=z.dtype)
        for idx in near.flatten().argsort():
            r, c = divmod(idx.item(), 8)
            if (r, c) == (i, j):
                break
            behind = torch.lerp(behind, g[r, c].sigmoid(), alpha[r, c])
        w = trans * alpha[i, j]
        color = g[i, j].sigmoid()
        contrast = color - behind
        analytic = np.array([-math.sin(math.radians(a)) * (j-u[i, j])/var * w * contrast,
                             w * color * (1-color), w * (1-o[i, j].sigmoid()) * contrast])
        # At a flat tie a sign change in the plane slope switches order.
        slope = (y.double() - i) * 1e-8
        jump = abs(pixel((slope, g, o)) - pixel((-slope, g, o))).item()
        assert jump > 1.e-5
    assert min(abs(auto)) > 1.e-6
    np.testing.assert_allclose(finite, auto, atol=1.e-9)
    np.testing.assert_allclose(analytic, auto, atol=1.e-10)
    return max(abs(finite-auto)), max(abs(analytic-auto)), jump


def read_csv(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = row.pop("kind"), row.pop("seed"), row.pop("arm")
            numeric = {k: float(v) if v else None for k, v in row.items()}
            assert all(v is None or math.isfinite(v) for v in numeric.values())
            yield key, numeric


def replay(splat, scene, kind, seed, arm, rec):
    case = Case(splat, scene, kind, seed)
    p = case.start(arm)
    pred = torch.stack([torch.cat([splat._render(p, st, a, bg) for st in case.strips])
                        for a, bg in zip(ANGLES, case.bg, strict=True)])
    img = (pred-case.y).square().mean()
    penalty = smooth(p[0]) * case.opt.smooth_weight
    extra = pair_loss(case.y, p[0])
    gs = [torch.autograd.grad(loss, p[0])[0] for loss in (img, penalty, extra)]
    for name, v in zip(("dir_img", "dir_reg", "dir_pair"), gs, strict=True):
        raw = case.direction(-v) if name != "dir_pair" or arm == "pair" else 0.
        np.testing.assert_allclose(raw, rec[name], rtol=2.e-5, atol=1.e-11)
    g = gs[0] + gs[1] + (gs[2] if arm == "pair" else 0.)
    first = -case.opt.lr_z * g / (g.abs() + 1.e-8)
    np.testing.assert_allclose(case.beta(first), rec["dbeta"], atol=2.e-8)
    if kind == "self" and arm == "exact":
        assert img == 0 and not gs[0].count_nonzero() and gs[1].norm() > 0
        # Apply the unregularized gradient rule at the exact initial state.
        ref = tuple(v.detach().clone() for v in p)
        opt = case.opt
        adam = torch.optim.Adam([{"params": [v], "lr": lr} for v, lr in
                                 zip(p, (opt.lr_z, opt.lr_gray, opt.lr_opacity), strict=True)])
        case.gradients(p, "flat0")
        assert all(v.grad.count_nonzero() == 0 for v in p)
        adam.step()
        assert all(torch.equal(v, w) for v, w in zip(p, ref, strict=True))


def records(splat, scene):
    checks = json.loads((HERE / "checks.json").read_text(encoding="utf-8"))
    assert checks["pins_lf"] == PINS and checks["plan_lf"] == digest(HERE / "plan.md")
    assert checks["threads"] == checks["interop"] == 1 and checks["device"] == "cpu"
    assert len(checks["stock_max_error"]) == 6 and max(checks["stock_max_error"].values()) == 0
    results = list(read_csv("results.csv"))
    expect = {(r, str(s), a) for r in ("independent", "self") for s in (3, 9) for a in ARMS}
    expect |= {("plane", "", a) for a in ("flat", "pair")}
    assert len(results) == len(expect) and set(dict(results)) == expect
    steps = defaultdict(list)
    for key, row in read_csv("steps.csv"):
        steps[key].append(row)
    assert set(steps) == expect
    for key, row in results:
        kind, seed, arm = key
        series = steps[key]
        assert [s["step"] for s in series] == list(range(1, STEPS+1))
        if kind != "plane":
            np.testing.assert_allclose(row["beta0"] + sum(s["dbeta"] for s in series),
                                       row["beta"], atol=2.e-7)
            if arm in ("flat", "pair", "plant", "exact"):
                replay(splat, scene, kind, int(seed), arm, series[0])
        if arm.endswith("0"):
            assert all(s["reg"] == s["work_reg"] == 0. for s in series)
        if arm != "pair":
            assert all(s["work_pair"] == 0. for s in series)
        for i, name in enumerate(("work_z", "work_g", "work_a")):
            np.testing.assert_allclose(sum(s[name] for s in series), row[name],
                                       atol=1.e-11, rtol=1.e-6)
            if i in FREEZE.get(arm, ()):
                assert all(s[name] == 0. for s in series)
    probes = list(read_csv("probes.csv"))
    assert len(probes) == 36
    assert {(k, row["step"]) for k, row in probes} == {
        (k, step) for k in expect if k[2] in ("flat", "plant") for step in PROBES}
    for key, row in probes:
        k = int(row["step"])
        pre = steps[key][k-1]["mse"]
        post = steps[key][k]["mse"] if k < STEPS else dict(results)[key]["rmse"]**2
        np.testing.assert_allclose(pre, row["base"], rtol=2.e-6)
        np.testing.assert_allclose(pre-post, row["drop_all"], atol=pre*2.e-6)
        summed = row["interaction"] + sum(row["drop_"+b] for b in "zga")
        np.testing.assert_allclose(summed, row["drop_all"], atol=1.e-11)
    for key, row in results:
        if key[0] != "plane":
            enough = min(row["rim_valid"], row["floor_valid"]) >= .75
            assert enough == (row["mean50_m"] is not None)
    print("checked 46 cases, 4600 steps, 36 replacements, 16 first-step replays")


def edge_records(splat, scene):
    from edge import EdgesExcluded
    rows = list(read_csv("edges.csv"))
    expected = {(r, s, a) for r, s in (("independent", "3"), ("independent", "9"), ("plane", ""))
                for a in ("flat", "pair")} | {("self", s, "init_only") for s in ("3", "9")}
    assert len(rows) == 8 and set(dict(rows)) == expected
    base = dict(read_csv("results.csv"))
    for (kind, seed, arm), row in rows:
        seed_int = int(seed) if seed else None
        case = EdgesExcluded(splat, scene, kind, seed_int)
        params = case.start("flat")
        prediction = case.predict(params).numpy()
        sq = (prediction.astype(float) - case.y.numpy())**2
        part = sq[:, :, (0, -1)].sum() / sq.sum()
        inside = np.sqrt(sq[:, :, 1:-1].mean())
        np.testing.assert_allclose([part, inside], [row["edge_fraction0"], row["inside_rmse0"]],
                                   rtol=2.e-7)
        np.testing.assert_allclose(np.sqrt(sq.mean()), base[kind, seed, "flat"]["rmse0"],
                                   rtol=2.e-7)
        if arm == "flat":
            original = Case(splat, scene, kind, seed_int)
            original_g = original.gradients(original.start(arm), arm)[3]
            masked_g = case.gradients(params, arm)[3]
            assert not torch.equal(original_g[0], masked_g[0])
            for a, b in zip(original_g, masked_g, strict=True):
                assert torch.equal(a[CORE], b[CORE])
        if arm != "init_only":
            np.testing.assert_allclose(row["full_rmse"]**2 * (1-row["edge_fraction"]),
                                       row["inside_rmse"]**2 * (N-2)/N, rtol=2.e-4)
    print("checked 6 masked runs and 2 edge controls")


def decisions():
    main = dict(read_csv("results.csv"))
    edge = dict(read_csv("edges.csv"))
    for kind in ("independent", "self"):
        def get(seed, arm, field="beta"):
            return main[kind, seed, arm][field]
        seeds = ("3", "9")
        keep = all(get(i, "plant") >= .75 and get(i, "flat") <= .25 for i in seeds)
        severe = all(get(i, "plant") <= .25 for i in seeds)
        smooth_effect = all(get(i, "plant0") - get(i, "plant") >= .2 for i in seeds)
        blocked = all(get(i, "holdGA") - get(i, "flat") >= .2 and
                      get(i, "flat", "work_g") + get(i, "flat", "work_a") >
                      get(i, "flat", "work_z") for i in seeds)
        print(kind, dict(keep=keep, severe=severe, smooth_effect=smooth_effect, blocked=blocked))
        if kind == "independent":
            def error(i, arm):
                return abs(get(i, arm, "center_m") - get(i, arm, "ref_m"))
            passed = all(get(i, "pair") - get(i, "flat") >= .2 and
                         error(i, "pair") < error(i, "flat") for i in seeds)
            passed &= main["plane", "", "pair"]["mae_m"] - main["plane", "", "flat"]["mae_m"] <= .02
            print("original pair screen", passed)
    print("post-hoc edge screen", all(edge[k]["mae_m"] < .5 * main[k]["mae_m"]
                                      for k in edge if k[0] == "plane"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=HERE.parents[1])
    s, sc = pinned(parser.parse_args().repo)
    print("ramp MSE at 1.25 px", plane_checks(s))
    print("FD error, analytic error, tie jump", local_checks(s))
    records(s, sc)
    edge_records(s, sc)
    decisions()
