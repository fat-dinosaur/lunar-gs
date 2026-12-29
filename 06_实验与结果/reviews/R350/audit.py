"""只检查四个初场的身份、接口、计算等价性及交叉变化。"""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import platform

from test_cross import b, expanded, ordering, repeat_results
from test_birth import verify_field
import numpy as np

# 固定旧场字节身份。不以旧场、参考深度或评价结果为输入。
OLD = {
    "solid_paths": "b8405cbed69058ec8e5d9e136f96aa2fdf7cf8911efb7e0ed64c3bb9ad685c3d",
    "solid_local": "06a868645acfef841780e489a3d312cc578ba9ace0532312b85fab42d65634ca",
    "sheet_local": "9a7766e1118840d23dcbaec2a616848c18cd5f0787674b03115b34bb893e135c",
}


def check(path, name, field, pair, p):
    with np.load(path, allow_pickle=False) as saved:
        errors = verify_field(saved, pair, p)
        for k in field:
            np.testing.assert_array_equal(field[k], saved[k])
        x, y, z = saved["xyz"].astype(float).T
        # 两眼分别投影，然后才取整。左起点须唯一，右像素不移行。
        u = b.base.F*x/z + b.base.CX
        v = b.base.F*y/z + b.base.CY
        r = b.base.F*(x-b.base.B)/z + b.base.CX
        points = np.stack([u, v, r])
        grid = np.rint(points).astype(int)
        np.testing.assert_allclose(points, grid, rtol=0, atol=1e-4)
        if (np.unique(grid[:2], axis=1).shape[1] != len(z)
                or np.any((grid[0]-5) % 3) or np.any((grid[1]-4) % 3)
                or np.any(grid[2] < 10) or np.any(grid[0] > 1275)
                or np.any((grid[1] < 4) | (grid[1] > 380))):
            raise AssertionError("起点或投影无效")
    buf = BytesIO()
    np.savez(buf, **field)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != hashlib.sha256(buf.getvalue()).hexdigest():
        raise AssertionError("逐字节回放失败")
    if name in OLD and OLD[name] != digest:
        raise AssertionError("旧场身份变化")
    return {"sha256": digest, "unique_origins": len(z), **errors}


def differences(a, z, common):
    for key in ("u", "v"):
        np.testing.assert_array_equal(a[key], z[key])
    np.testing.assert_array_equal(a["d"] > 0, z["d"] > 0)
    mask_a, mask_z = a["keep"], z["keep"]
    distances = np.abs(a["d"]-z["d"])
    def changes(mask):
        return {
            "n": int(mask.sum()),
            "changed_d": int((mask & (distances > 0)).sum()),
            "changed_d_ge4": int((mask & (distances >= 4)).sum()),
            "changed_slope": int((mask & (a["slope2"] != z["slope2"])).sum()),
        }
    return {"both": changes(mask_a & mask_z), "all_four": changes(common),
            "first_only": int((mask_a & ~mask_z).sum()),
            "second_only": int((mask_z & ~mask_a).sum()),
            "neither": int((~mask_a & ~mask_z).sum())}


def direct_check(pair):
    """固定斜率逐样点对照。预定三组视差，左边界、内部、右边界三处。"""
    l, r, ml, mr = pair
    dl, vl, _ = b.base.prepare(l, ml, 5)
    dr, vr, _ = b.base.prepare(r, mr, 10)
    differences = []
    for d in (64, 155, 367):
        planes = dict(b.horizontal(l, r, dl, dr, d-4, d+4, "solid"))
        for g2 in b.base.SLOPES2:
            score = b.slanted(planes, d, g2, l.shape[0])
            for u, v in ((d+10, 4), (641, 193), (1274, 379)):
                row = (v-4)//3
                if vl[row, u] and vr[row, u-d]:
                    exact = expanded(l, r, u, v, d, g2)
                    differences.append(abs(float(score[row, u])-exact))
    if not differences or max(differences) > 1e-7:
        raise AssertionError("水平展开未复现")
    return {"checked": len(differences), "max_abs_difference": max(differences)}


def joint_moves(picks, common):
    def move(k):
        return picks[k+"_paths"]["d"][common] - picks[k+"_local"]["d"][common]
    d, f = move("solid"), move("sheet")
    a, z = np.abs(d) >= 4, np.abs(f) >= 4
    return {"n": int(common.sum()), "both_ge4": int((a & z).sum()),
            "solid_only_ge4": int((a & ~z).sum()), "sheet_only_ge4": int((~a & z).sum()),
            "same_sign_both_ge4": int((a & z & (np.sign(d) == np.sign(f))).sum()),
            "same_shift_both_ge4": int((a & z & (d == f)).sum())}


def replay(input_path, folder):
    pair = b.base.load(input_path)
    rows, picks = {}, {}
    for kernel in b.VARIANCE:
        for mode in b.MODES:
            name = kernel+"_"+mode
            field, p, info = b.initialize(pair, kernel, mode)
            path = folder / ("R350_"+name+".npz")
            rows[name] = {**info, **check(path, name, field, pair, p)}
            picks[name] = p
    common = np.logical_and.reduce([p["keep"] for p in picks.values()])
    contrasts = {}
    for a, z in (("solid_paths", "sheet_paths"), ("solid_local", "sheet_local"),
                 ("solid_paths", "solid_local"), ("sheet_paths", "sheet_local")):
        contrasts[a+"_vs_"+z] = differences(picks[a], picks[z], common)
    return {"source_sha256": b.base.SOURCE, "python": platform.python_version(),
            "numpy": np.__version__, "opencv": b.cv2.__version__,
            "fields": rows, "contrasts": contrasts, "synthetic_repeat": repeat_results(),
            "direct": direct_check(pair), "joint_moves": joint_moves(picks, common),
            "synthetic_order": ordering()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_npz", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.input_npz, args.directory), allow_nan=False,
                     sort_keys=True, indent=2))
