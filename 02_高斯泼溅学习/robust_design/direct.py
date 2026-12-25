"""探索性追加检验。设计只用完整首图 R 或事先给定的系数盒，统计量只用 Y。"""

import csv
from pathlib import Path

from finite import np, ndtr, ndtri, ALPHA, Z, P, certify, certify_box, coefficient_box
from simulate import THETA, rng, check_nodes, sampling, cases, simple_pair

HERE = Path(__file__).resolve().parent
# 另设强先验。中心、频率、相位范围是外加假设，不能解释为从图像估计所得。
PRIOR = coefficient_box(
    np.array([0.45, 0.12, 0.0, 0.06, 0.0]), np.array([0.05, 0.03, 0.04, 0.04, 0.04])
)


def main():
    data = []
    for name, c in cases():
        if name not in (
            "x2",
            "x4",
            "x6",
            "x8",
            "y4",
            "diag4",
            "near_shape",
            "texture",
            "combined",
            "warp_half_mm",
            "warp_3mm",
            "quiet8",
        ):
            continue
        for fixed in ([False, True] if name in ("x4", "x8", "texture") else [False]):
            if fixed:
                z = ndtri(1 - ALPHA)
                r = certify_box(PRIOR, c, True, z)
            else:
                z = Z
                raw = P @ THETA + c.ref * rng(0).standard_normal(len(P))
                r = certify(raw, c, True)
            h0, h1, k = r["h0"], r["h1"], r["k"]
            est, rad = r["box"][:2]
            assert (abs(THETA - est) <= rad).all()
            pair = simple_pair(c)
            upper = ndtr(pair["pair_norm"] / c.new - z)
            assert r["power"] <= upper + 1.0e-10
            low, high = check_nodes(c, r, True)
            row = dict(
                case=name,
                design="prior" if fixed else "guide",
                eps=c.eps,
                gap_raw=r["gap"][0],
                gap_projected=r["gap"][1],
                chosen=k,
                B0=h0["bound"][k],
                B1=h1["bound"][k],
                gap=r["gap"][k],
                reject=int(not r["active"]),
                lower=r["power"],
                upper=upper,
                off_max0=low,
                off_min1=high,
            )
            if name == "x4" and not fixed:
                mc = sampling(c, r, True)
                for label in ("flat", "pit"):
                    row[label + "_analytic"] = mc[label]["expected"]
                    row[label + "_hits"] = mc[label]["hits"]
            print(name, row["design"], row["gap"], row["lower"], row["upper"], flush=True)
            data.append(row)
    with (HERE / "direct.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = list(dict.fromkeys(k for row in data for k in row))
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in data:
            writer.writerow({k: f"{v:.12g}" if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
    main()
