"""Reproduce a paired, development-only intervention study on a pinned CPU renderer."""
import os
import sys

sys.dont_write_bytecode = True
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import scipy
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
HERE = Path(__file__).resolve().parent
PINS = {
    "splat": "53e177062f720e21b6d8f1d98c45692c3a96fd38331ac2406274ae9d59dde8b9",
    "scene": "99dc8b77440587b798dc964fedb5c2eed784eb879a94c6813a09a251ea20d014",
}
N, GSD, STEPS, SEED = 64, 0.5, 100, 11
ANGLES = (-16., 16.)
CORE = np.s_[8:-8, 8:-8]
CFG = dict(n=N, gsd_m=GSD, depth_ratio=0.13, sun_elevation_deg=42, subpixels=3,
           detector_sigma_px=0.65, texture_sd=0.12)
ARMS = ("stock", "flat", "plant", "flat0", "plant0", "holdG", "holdA", "holdGA",
        "known", "exact", "pair")
FREEZE = {"holdG": (1,), "holdA": (2,), "holdGA": (1, 2), "known": (1, 2)}
PROBES = (1, 10, 50, 100)


def digest(path):
    # Accept the same source checked out with CRLF or LF.
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def pinned(repo):
    src = (repo / "05_算法代码/src").resolve()
    for name, expected in PINS.items():
        if digest(src / "lunargs" / (name + ".py")) != expected:
            raise ValueError(f"source mismatch for {name}")
    sys.path.insert(0, str(src))
    from lunargs import splat, scene
    for module in (splat, scene):
        if Path(module.__file__).resolve().parent != src / "lunargs":
            raise RuntimeError("unexpected import location")
    return splat, scene


def pair_loss(images, z, angles=ANGLES):
    """Two observations sampled at the same hypothesized grid vertex."""
    cx = (z.shape[1] - 1) / 2
    x = torch.arange(z.shape[1], dtype=z.dtype)[None, 8:-8] - cx
    values = []
    for image, angle in zip(images, angles, strict=True):
        a = math.radians(angle)
        u = cx + x * math.cos(a) - z[CORE] * math.sin(a)
        left = u.floor().long()
        # Interior only. Invalid gathers deliberately fail instead of padding a ray.
        lo = image[8:-8].gather(1, left)
        hi = image[8:-8].gather(1, left + 1)
        values.append(torch.lerp(lo, hi, u - left))
    return (values[0] - values[1]).square().mean()


def ramp(dtype=torch.float32):
    x = torch.arange(N, dtype=dtype) - (N - 1) / 2
    return (.33 + .004 * x / math.cos(math.radians(16))).expand(2, N, N).contiguous()


def smooth(z):
    return z.diff(dim=0).square().mean() + z.diff(dim=1).square().mean()


class Case:
    def __init__(self, splat, scene, kind, seed):
        self.s = splat
        self.kind, self.seed = kind, seed
        self.opt = splat._Options(chunk_rows=32)
        self.strips = list(splat._strips(N, N, 32, torch.device("cpu"), self.opt))
        self.patch = None
        if kind == "plane":
            self.truth = np.zeros((N, N))
            self.y = ramp()
        else:
            if seed not in (3, 9) or kind not in ("independent", "self"):
                raise ValueError("development textures only")
            self.patch = scene.Patch.make(CFG, seed, 16.)
            self.truth = self.patch.ground()
            self.rim, self.floor = self.patch.regions()
            self.y = torch.tensor(self.patch.image_stack("P", ANGLES), dtype=torch.float32)
        _, self.bg = splat._initialize(self.y, ANGLES, SEED, self.opt)
        if self.patch:
            gray = torch.tensor(self.patch.render("P", 0.), dtype=torch.float32)
            self.teacher = (torch.tensor(self.truth / GSD, dtype=torch.float32),
                            torch.logit(gray.clamp(.02, .98)),
                            torch.full_like(gray, self.opt.init_opacity_logit))
            if kind == "self":
                self.y = self.predict(self.teacher)
            t = torch.zeros((N, N), dtype=torch.float64)
            t[CORE] = torch.tensor(self.truth[CORE] / GSD)
            t[CORE] -= t[CORE].mean()
            self.norm = t.norm().item()
            self.unit = t / self.norm

    @torch.no_grad()
    def predict(self, params):
        return torch.stack([torch.cat([self.s._render(params, st, angle, bg)
                                      for st in self.strips])
                            for angle, bg in zip(ANGLES, self.bg, strict=True)])

    @torch.no_grad()
    def arrays(self, params):
        rows = [self.s._render(params, st, 0., 0., extract_gsd=GSD) for st in self.strips]
        return {k: torch.cat([r[k] for r in rows]).numpy() for k in rows[0]} | {
            "fitted": self.predict(params).numpy()}

    def direction(self, x):
        return (self.unit * x).sum().item() if self.patch else None

    def beta(self, z):
        return self.direction(z) / self.norm if self.patch else None

    def depth(self, h):
        return self.patch.measure(h) if self.patch else None

    def start(self, arm):
        params, _ = self.s._initialize(self.y, ANGLES, SEED, self.opt)
        with torch.no_grad():
            if arm != "stock":
                params[0].zero_()
            if arm in ("plant", "plant0", "exact"):
                params[0].copy_(self.teacher[0])
            if arm in ("known", "exact"):
                for i in (1, 2):
                    params[i].copy_(self.teacher[i])
        return params

    def residual(self, pred, i, st):
        return pred - self.y[i, st.region]

    def gradients(self, params, arm):
        total = 0.
        for i, angle in enumerate(ANGLES):
            for st in self.strips:
                pred = self.s._render(params, st, angle, self.bg[i])
                loss = self.residual(pred, i, st).square().sum() / self.y.numel()
                total += loss.item()
                loss.backward()
        img_g = tuple(x.grad.clone() for x in params)
        z = params[0]
        penalty = (0. if arm.endswith("0") else self.opt.smooth_weight) * smooth(z)
        if not arm.endswith("0"):
            penalty.backward()
        zg = z.grad.clone()
        extra = pair_loss(self.y, z)
        if arm == "pair":
            extra.backward()
        return total, penalty.item(), extra.item(), img_g, zg - img_g[0], z.grad - zg

    @torch.no_grad()
    def replace(self, before, after):
        def mse(p):
            return (self.predict(p).double() - self.y).square().mean().item()
        base = mse(before)
        single = {}
        for j, name in enumerate("zga"):
            temp = list(before)
            temp[j] = after[j]
            single["drop_" + name] = base - mse(temp)
        all_drop = base - mse(after)
        return dict(base=base, **single, drop_all=all_drop, interaction=all_drop-sum(single.values()))

    def run(self, arm, steps, probes):
        params = self.start(arm)
        z = params[0]
        opt = self.opt
        adam = torch.optim.Adam([{"params": [p], "lr": lr} for p, lr in
                                 zip(params, (opt.lr_z, opt.lr_gray, opt.lr_opacity), strict=True)])
        key = dict(kind=self.kind, seed=self.seed, arm=arm)
        beta0 = self.beta(z.detach())
        work = np.zeros(3)
        for k in range(1, STEPS + 1):
            adam.zero_grad(set_to_none=True)
            before = tuple(x.detach().clone() for x in params)
            mse, penalty, extra, gi, gr, gp = self.gradients(params, arm)
            if k == 1:
                first = mse
                if arm == "exact" and self.kind == "self":
                    assert mse == 0 and all(not g.count_nonzero() for g in gi)
                    assert gr.norm() > 0
            for j in FREEZE.get(arm, ()):
                params[j].grad = None
            adam.step()
            after = tuple(x.detach() for x in params)
            dz, dg, da = delta = tuple(b - a for a, b in zip(before, after, strict=True))
            w = [-(g.double() * d).sum().item() for g, d in zip(gi, delta, strict=True)]
            work += w
            record = dict(**key, step=k, mse=mse, reg=penalty, pair_mse=extra,
                          dir_img=self.direction(-gi[0]), dir_reg=self.direction(-gr),
                          dir_pair=self.direction(-gp), dbeta=self.beta(dz),
                          drim_m=GSD*dz[self.rim].mean().item() if self.patch else None,
                          dfloor_m=GSD*dz[self.floor].mean().item() if self.patch else None,
                          work_z=w[0], work_g=w[1], work_a=w[2],
                          work_reg=-(gr.double()*dz).sum().item(),
                          work_pair=-(gp.double()*dz).sum().item())
            steps.append(record)
            if k in PROBES and arm in ("flat", "plant"):
                probes.append(dict(**key, step=k, **self.replace(before, after)))
        arrays = self.arrays(after)
        if any(not np.isfinite(v).all() for v in arrays.values()):
            raise ValueError("nonfinite field")
        h = after[0].numpy() * GSD
        mean = arrays["mean_m"]
        valid = arrays["opacity"] >= .5
        masked_depth = self.depth(np.where(valid, mean, np.nan))
        if self.patch and math.isnan(masked_depth):
            masked_depth = None  # region coverage below 0.75, never score as zero
        summary = dict(**key, beta0=beta0, beta=self.beta(after[0]), ref_m=self.depth(self.truth),
                       center_m=self.depth(h), mean_m=self.depth(mean),
                       mean50_m=masked_depth, coverage=valid[CORE].mean(),
                       rim_valid=valid[self.rim].mean() if self.patch else None,
                       floor_valid=valid[self.floor].mean() if self.patch else None,
                       mae_m=abs(h-self.truth)[CORE].mean(),
                       bias_m=(h-self.truth)[CORE].mean(), sd_m=(h-self.truth)[CORE].std(),
                       rmse0=math.sqrt(first),
                       rmse=np.sqrt(np.mean((arrays["fitted"].astype(float)-self.y.numpy())**2)),
                       work_z=work[0], work_g=work[1], work_a=work[2])
        return summary, arrays


def write_csv(name, rows):
    def fmt(value):
        if isinstance(value, (float, np.floating)):
            if not math.isfinite(value):
                raise ArithmeticError(name)
            return format(value, ".8g")
        return value
    with (HERE / name).open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: fmt(v) for k, v in row.items()} for row in rows)


def main(repo):
    splat, scene = pinned(repo)
    checks = dict(pins_lf=PINS, plan_lf=digest(HERE / "plan.md"),
                  python=sys.version.split()[0], torch=torch.__version__, numpy=np.__version__,
                  scipy=scipy.__version__, threads=torch.get_num_threads(),
                  interop=torch.get_num_interop_threads(), device="cpu")
    assert checks["threads"] == checks["interop"] == 1
    steps, probes, results = [], [], []
    for kind, seeds in (("independent", (3, 9)), ("self", (3, 9)), ("plane", (None,))):
        for seed in seeds:
            case = Case(splat, scene, kind, seed)
            for arm in ARMS if case.patch else ("flat", "pair"):
                row, arrays = case.run(arm, steps, probes)
                results.append(row)
                print(kind, seed, arm, "beta", row["beta"], "mae", row["mae_m"], flush=True)
                if (kind, seed, arm) == ("independent", 3, "stock"):
                    ref = splat.fit_scene(case.y, ANGLES, GSD, steps=STEPS, seed=SEED,
                                          device="cpu", chunk_rows=32)
                    checks["stock_max_error"] = {k: float(abs(ref[k]-v).max())
                                                 for k, v in arrays.items()}
                    assert max(checks["stock_max_error"].values()) == 0
    assert len(steps) == 4600 and len(probes) == 36 and len(results) == 46
    pinned(repo)
    for name, rows in (("steps.csv", steps), ("probes.csv", probes), ("results.csv", results)):
        write_csv(name, rows)
    (HERE / "checks.json").write_text(json.dumps(checks, indent=2) + "\n",
                                       encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=HERE.parents[1])
    main(parser.parse_args().repo)
