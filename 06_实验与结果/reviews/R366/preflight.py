"""R366. Recompute non-content checks only. No matching, reconstruction, or evaluation."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]/"04_月球数据"))
import 通用立体验证 as mb
from 通用立体验证 import access as a

SNAPSHOT = HERE/"preflight.json"


def summarize(root):
    pins = a.pinned()
    result = {}
    for scene in a.SCENES:
        record = {"missing": [f for f in a.FILES if (scene, f) not in pins]}
        result[scene] = record
        if a.FILES[0] in record["missing"]:
            continue
        data = a.checked_bytes(root, scene, a.FILES[0], pins)
        c, clean = a.camera_only(data)
        a.require(data == clean, "only geometry in local calibration")
        for name in a.FILES[1:]:
            if (scene, name) in pins:
                a.verify_png(a.checked_bytes(root, scene, name, pins), c)
        record.update(native_wh=[c.width, c.height], baseline_mm=c.baseline_mm, f_px=c.f,
                      doffs_px=c.doffs, residual_cx_px=round(c.delta-c.doffs, 9),
                      camera_first_center=c.first_center)
        for key, limit in (("compact", 0), ("wide", None)):
            g = mb.center(c, dmax=limit)
            mask = g.masks()
            x, y, r, b = g.core
            count = [int(layer[y:b, x:r].sum()) for layer in mask]
            details = dict(canvas_wh=[g.width, g.height], core_xyxy=list(g.core),
                           core_left_xy=[round(float(v), 6) for v in g.left.inverse([x, y])],
                           core_right_xy=[round(float(v), 6) for v in g.right.inverse([x, y])],
                           principal_px=[round(g.rig()[k], 6) for k in ("cx", "cy")],
                           core_supported_counts=count, decoded=False)
            a.require(np.allclose(g.left.intrinsics(c, 0), g.right.intrinsics(c, 1),
                                  rtol=0., atol=1e-9), "virtual K differs")
            if scene == a.SCENES[0] and not record["missing"]:
                pair = mb.load_development(root, dmax=limit)
                a.require(pair.rgb.shape == (2, g.height, g.width, 3)
                          and pair.rgb.dtype == np.float32 and np.array_equal(pair.valid, mask),
                          "development array contract")
                details["decoded"] = True
                del pair
            record[key] = details
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--show", action="store_true", help="print non-content metadata")
    args = p.parse_args()
    checks = summarize(args.cache)
    if args.show:
        print(json.dumps(checks, ensure_ascii=False, indent=2))
    if json.loads(SNAPSHOT.read_text("utf8")) != checks:
        raise SystemExit("The recomputed preflight differs from the snapshot.")
    for scene, record in checks.items():
        print(scene, "INCOMPLETE" if record["missing"] else
              "DECODED" if record["wide"]["decoded"] else "HEADER + HASH ONLY")
    if any(r["missing"] for r in checks.values()):
        raise SystemExit("One or more candidate files missing.")
