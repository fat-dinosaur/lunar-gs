"""复算原表的排序、阶段差和分箱误差。仅用标准库，只读本目录 CSV。"""
import argparse
import csv
from collections import defaultdict
from decimal import Decimal as D
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def ranks(details):
    # 表号、场景、方法是联合主键。各文的同名场景不混合。
    tables = defaultdict(lambda: defaultdict(dict))
    for row in read("appearance_height.csv"):
        cells = tables[row["source"]][row["site"]]
        model = row["method"]
        assert model not in cells
        cells[model] = D(row["psnr_db"]), D(row["mae_m"])
    counts = {k: (len(s), sum(map(len, s.values()))) for k, s in tables.items()}
    assert counts == {"RPC2": (7, 21), "Surf3": (7, 21),
                      "Shadow1": (10, 37), "Shadow3": (5, 20)}
    print("table   reversed/comparable ties   margin_subset   top_miss/sites   mean_regret_m")
    for key, sites in tables.items():
        flips = pairs = ties = large_flips = large_pairs = 0
        regret = []
        for site, methods in sites.items():
            for a, b in combinations(methods, 2):
                dp = methods[a][0] - methods[b][0]
                de = methods[a][1] - methods[b][1]
                if not dp or not de:
                    ties += 1
                    continue
                # PSNR 越大越好，MAE 越小越好。同号意味着偏好不同。
                flip = dp * de > 0
                pairs += 1
                flips += flip
                if abs(dp) >= D("0.20") and abs(de) >= D("0.10"):
                    large_pairs += 1
                    large_flips += flip
                if details and flip:
                    print("flip", key, site, a, b, "dPSNR", dp, "dMAE", de)
            best = max(p for p, _ in methods.values())
            picked = [e for p, e in methods.values() if p == best]
            floor = min(e for _, e in methods.values())
            if len(picked) > 1:
                print("top tie", key, site, "regret range", min(picked)-floor, max(picked)-floor)
            gap = sum(picked) / len(picked) - floor  # 并列最高按均匀随机选择的期望
            regret.append(gap)
            if details:
                print("regret", key, site, gap)
        print(f"{key:8} {flips:2}/{pairs:<2} {ties:9} {large_flips:9}/{large_pairs:<2}"
              f" {sum(g > 0 for g in regret):11}/{len(sites):<2} {sum(regret)/len(regret):17.3f}")


def stages():
    print("stereo group region   raw-minus-geo_m   geo-minus-full_m")
    seen = set()
    for row in read("stereo_stages.csv"):
        key = tuple(row[k] for k in ("stereo", "group", "region"))
        assert key not in seen
        seen.add(key)
        a, b, c = (D(row[k]) for k in ("raw_m", "no_diffusion_m", "full_m"))
        print(*key, f"{a-b:+.2f}", f"{b-c:+.2f}")
    assert len(seen) == 12


def bins():
    rows = list(read("height_bins.csv"))
    assert [D(r["confidence_lower"]) for r in rows] == [D(i)/5 for i in range(5)]
    print("lowest_bin coverage_pct EOGS_m dominant_m dominant-minus-EOGS_m")
    weight = base = dominant = D(0)
    for row in reversed(rows):
        w = D(row["coverage_pct"])
        weight += w
        base += w * D(row["eogs_mae_m"])
        dominant += w * D(row["dominant_mae_m"])
        print(row["confidence_lower"], f"{weight:.2f}", f"{base/weight:.3f}",
              f"{dominant/weight:.3f}", f"{(dominant-base)/weight:+.3f}")
    assert weight == 100


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", action="store_true", help="显示每次反转及各区择优损失")
    ranks(parser.parse_args().details)
    stages()
    bins()
