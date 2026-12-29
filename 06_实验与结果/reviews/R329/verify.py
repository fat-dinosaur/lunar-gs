"""重放 R329 的双核试验并对两个导出文件逐行复核。只写标准输出。"""
import argparse
import hashlib
import json
from pathlib import Path
import platform

from test_birth import flips, synthetic, verify_field
import birth as b
import cv2
import numpy as np


def check_paired(a, z, domain):
    for key in ("u", "v"):
        np.testing.assert_array_equal(a[key], z[key])
    np.testing.assert_array_equal(a["d"] > 0, z["d"] > 0)
    common = domain & a["keep"] & z["keep"]
    raw = domain & (a["d"] > 0)
    change = np.abs(a["d"] - z["d"])
    return {
        "domain": int(domain.sum()),
        "any_depth": int(raw.sum()),
        "changed_best_cost_over_1e-7": int(
            (np.abs(a["best"][raw] - z["best"][raw]) > 1e-7).sum()),
        "changed_raw_disparity": int((raw & (change > 0)).sum()),
        "changed_raw_disparity_ge4": int((raw & (change >= 4)).sum()),
        "both": int(common.sum()),
        "solid_only": int((domain & a["keep"] & ~z["keep"]).sum()),
        "sheet_only": int((domain & z["keep"] & ~a["keep"]).sum()),
        "neither": int((domain & ~a["keep"] & ~z["keep"]).sum()),
        "changed_common_disparity": int((common & (change > 0)).sum()),
        "changed_common_disparity_ge4": int((common & (change >= 4)).sum()),
        "changed_common_slope": int((common & (a["slope2"] != z["slope2"])).sum()),
    }


def field_stats(arrays):
    scale = arrays["scale"]
    ratio = scale[:, 0] / scale[:, 2]
    return {
        "min_scale_m": float(scale.min()), "max_scale_m": float(scale.max()),
        "median_axis_ratio": float(np.median(ratio)), "max_axis_ratio": float(ratio.max()),
        "axis_ratio_gt50": int((ratio > 50).sum()),
        "alpha_range": [float(arrays["alpha"].min()), float(arrays["alpha"].max())],
        "gray_range": [float(arrays["gray"].min()), float(arrays["gray"].max())],
    }


def observed(pair, paths):
    table = {}
    raw = []
    for kernel, path in zip(("solid", "sheet"), paths, strict=True):
        field, p, counts = b.initialize(pair, kernel)
        with np.load(path, allow_pickle=False) as saved:
            errors = verify_field(saved, pair, p)
            for key in field:
                np.testing.assert_array_equal(saved[key], field[key])
        with open(path, "rb") as f:
            fingerprint = hashlib.file_digest(f, "sha256").hexdigest()
        stats = field_stats(field)
        keep = p["keep"]
        stats["slope2_counts"] = {str(g): int((p["slope2"][keep] == g).sum())
                                  for g in sorted(b.SLOPES2)}
        stats["endpoint_disparity"] = int(np.isin(p["d"][keep], [64, 367]).sum())
        total = sum(counts[k] for k in (
            "no_support", "no_distant_rival", "weak_texture", "high_cost", "ambiguous",
            "reverse_conflict", "reverse_ambiguous", "accepted"))
        if total != counts["anchors"]:
            raise AssertionError("射线计数不闭合")
        table[kernel] = {"sha256": fingerprint, **counts, **stats, **errors}
        raw.append(p)
    table["paired"] = check_paired(*raw, np.ones_like(raw[0]["keep"]))
    return table


def simulated(slope):
    pair, truth = synthetic(slope)
    picks = [b.initialize(pair, kernel)[1] for kernel in ("solid", "sheet")]
    domain = picks[0]["u"] >= 377
    common = picks[0]["keep"] & picks[1]["keep"] & domain
    stats = check_paired(*picks, domain)
    for kernel, p in zip(("solid", "sheet"), picks, strict=True):
        selected = domain & p["keep"]
        wrong = np.abs(p["d"] - truth[p["v"]]) > 1
        stats[kernel] = {
            "correct_within_1px": int((selected & ~wrong).sum()),
            "wrong_gt1px": int((selected & wrong).sum()),
            "rejected": int((domain & ~selected).sum()),
            "wrong_gt1px_common": int((common & wrong).sum()),
            "wrong_slope": int((selected & (p["slope2"] != 2*slope)).sum()),
        }
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input_file", "solid", "sheet"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = {
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "opencv": cv2.__version__},
        "source_sha256": b.SOURCE,
        "A_30": observed(b.load(args.input_file), [args.solid, args.sheet]),
        "synthetic": {str(g): simulated(g) for g in (-1, 0, 1)},
        "adversarial_raw_d_best_alt": flips(),
    }
    print(json.dumps(report, allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
