"""Post-hoc edge check. The nominal detector footprint sets the mask, without tuning."""
import argparse
import math
from pathlib import Path

from experiment import ANGLES, HERE, N, Case, np, pinned, torch, write_csv


class EdgesExcluded(Case):
    def __init__(self, *args):
        super().__init__(*args)
        x = torch.arange(N) - (N - 1) / 2
        self.mask = torch.stack([x.abs() <= N * .5 * math.cos(math.radians(a)) for a in ANGLES])
        assert self.mask[:, 1:-1].all() and not self.mask[:, (0, -1)].any()
        assert all(torch.equal(bg > 0, mask) for bg, mask in zip(self.bg, self.mask, strict=True))

    def residual(self, pred, i, st):
        return super().residual(pred, i, st) * self.mask[i]

    def loss_split(self, fitted):
        err = (fitted.astype(float) - self.y.numpy())**2
        inside = (err * self.mask.numpy()[:, None, :]).sum()
        return 1 - inside / err.sum(), math.sqrt(inside / (2*N*(N-2)))


def main(repo):
    s, sc = pinned(repo)
    rows = []
    for kind, seeds in (("independent", (3, 9)), ("plane", (None,)), ("self", (3, 9))):
        for seed in seeds:
            case = EdgesExcluded(s, sc, kind, seed)
            initial = case.predict(case.start("flat")).numpy()
            share, inside = case.loss_split(initial)
            first = dict(kind=kind, seed=seed, edge_fraction0=share, inside_rmse0=inside)
            if kind == "self":
                rows.append(first | dict(arm="init_only"))
                continue
            for arm in ("flat", "pair"):
                trace = []
                row, arrays = case.run(arm, trace, [])
                np.testing.assert_allclose(row["rmse0"], inside*math.sqrt((N-2)/N), rtol=1e-6)
                if case.patch:
                    np.testing.assert_allclose(sum(t["dbeta"] for t in trace), row["beta"],
                                               atol=1.e-6)
                end_share, end_inside = case.loss_split(arrays["fitted"])
                rows.append(first | dict(arm=arm, beta=row["beta"], center_m=row["center_m"],
                                         mean_m=row["mean_m"], mae_m=row["mae_m"],
                                         bias_m=row["bias_m"], sd_m=row["sd_m"],
                                         full_rmse=row["rmse"], inside_rmse=end_inside,
                                         edge_fraction=end_share))
                print(kind, seed, arm, "beta", row["beta"], "mae", row["mae_m"], flush=True)
    pinned(repo)
    write_csv("edges.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=HERE.parents[1])
    main(parser.parse_args().repo)
