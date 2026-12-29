"""只读取预测侧。直接调用两份冻结实现，并在同一份 1/16 px 原始输出上交换后处理。"""
import hashlib
from pathlib import Path
import sys
from unittest.mock import patch

from inputs316 import (HERE, REC, ROOT, SHAPE, check, count, get_j, hashes, manifests,
                       np, read, same, save, strips, verified)

import cv2 as cv

sys.path.insert(0, str(ROOT / "05_算法代码/polar_pair"))
sys.path.insert(0, str(HERE.parent / "R288"))
import predict as old
import cpu_stereo as new

cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
cv.setRNGSeed(42)
check(cv.getNumThreads() == 1 and not cv.ocl.useOpenCL(), "CPU 设置")
PARAMS = dict(minDisparity=64, numDisparities=304, blockSize=5, P1=400, P2=1600,
              disp12MaxDiff=1, preFilterCap=31, uniquenessRatio=10,
              speckleWindowSize=100, speckleRange=2, mode=cv.STEREO_SGBM_MODE_SGBM)
MAKE = cv.StereoSGBM_create


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def extent(mask):
    x = np.flatnonzero(mask.any(axis=0))
    return [int(x[0]), int(x[-1])] if x.size else []


def inside(a, b, mask):
    r = compare(np.where(mask, a, np.nan), np.where(mask, b, np.nan))
    r["neither"] -= count(~mask)
    r["area"] = count(mask)
    r["x_region"] = extent(mask)
    return r


def compare(a, b):
    va, vb = np.isfinite(a), np.isfinite(b)
    shared = va & vb
    changed = shared & (a != b)
    shift = abs(a[changed] - b[changed])
    return dict(common=count(shared), changed=count(changed), x_changed=extent(changed),
                max_delta_px=float(shift.max()) if shift.size else None,
                only_first=count(va & ~vb), only_second=count(vb & ~va),
                x_support=extent(va ^ vb), neither=count(~(va | vb)))


def output(q):
    check(q.dtype == np.int16 and np.all((q == 63*16) | ((q >= 64*16) & (q < 368*16))),
          "视差上界或拒答码")
    return np.where(q == 63*16, np.float32(np.nan), q.astype(np.float32) / 16)


def addresses(q):
    # 两种写法都用整数演算。奇整数 + 1/2 时，新写法预期向左再退一格。
    x = np.arange(q.shape[1], dtype=np.int32)
    before = x - (q + 7) // 16
    after = x - (q + 8) // 16 + ((q % 32) == 8)
    check(np.array_equal(before - after, (q % 32) == 24), "半整数的奇偶")
    return before, after


def apply_masks(q, vl, vr):
    d = output(q)
    w = d.shape[1]
    left = np.isfinite(d) & vl
    locs = addresses(q)
    fields = []
    for loc in locs:
        right = np.take_along_axis(vr, loc.clip(0, w - 1), axis=1)
        fields.append(np.where(left & right & (loc >= 0) & (loc < w), d, np.nan))
    return fields, count(left & (locs[0] != locs[1]))


def run_pair(images, vl, vr):
    # 只拦截构造入口核对参数，compute 仍交给 OpenCV 原函数。退出上下文即恢复。
    a, b = images
    gray = [new._g(x) for x in (a, b)]
    legacy = [tuple(old.gray(x[k]) for x in (a, b)) for k in (0, 1)]
    raw, fields, ties = {}, {}, {}
    for constant in (127, 31):
        class Recorder:
            def __init__(self, **params):
                check(params == PARAMS, "SGBM 参数")
                self.model = MAKE(**params)

            def compute(self, left, right):
                for img, g in zip((left, right), gray):
                    same(img[:, :, :2], g.transpose(1, 2, 0), "平方根灰度或灯序")
                    check(np.all(img[:, :, 2] == constant), "第三通道")
                q = self.model.compute(left, right)
                raw[constant] = q.copy()
                return q

        with patch.object(cv, "StereoSGBM_create", Recorder):
            if constant == 127:
                actual = old.joint(*legacy, vl, vr)
            else:
                actual = new._sgm(new._pack(gray[0]), new._pack(gray[1]), vl, vr, 2)
        (first, second), ties[constant] = apply_masks(raw[constant], vl, vr)
        same(actual, first if constant == 127 else second, "独立整数复算未吻合")
        fields[f"{constant}F"] = first
        fields[f"{constant}R"] = second
    return raw, fields, ties, [digest(g) for g in gray]


def synthetic():
    # 以下尺寸为 R288 接口下限。平移后不回卷，未覆盖列置零。两灯完全相同。
    x = np.broadcast_to(np.arange(400, dtype=np.uint16), (9, 400))
    left = np.stack([1 + 6*x]*2)
    right = np.zeros_like(left)
    right[:, :, :-96] = left[:, :, 96:]
    m = np.ones_like(left, bool)
    ml, mr = new._check(left, right, m, m)
    raw, fields, _, _ = run_pair((left, right), ml, mr)
    r = compare(fields["127F"], fields["31R"])
    check((r["changed"], r["only_first"], r["only_second"]) == (5, 0, 5), "常色反例")
    check([raw[c][4, 396:398].tolist() for c in (127, 31)] == [[1600, 1008], [1601, 1600]],
          "第 4 行见证")
    # 事后机制探针，仅改人工例的唯一性或斑块项，不进入实拍预测。
    for name, edit in (("no_uniqueness", {"uniquenessRatio": 0}),
                       ("no_speckle", {"speckleWindowSize": 0})):
        out = []
        for c in (127, 31):
            v = [np.dstack((*new._g(z), np.full_like(ml, c, dtype=np.uint8)))
                 for z in (left, right)]
            out.append(MAKE(**(PARAMS | edit)).compute(*v))
        r[name] = count(out[0] != out[1])
    # 仅一处给定原生输出。x=100，奇数 65.5 沿用 35 或落到 34，偶数 64.5 同落 36。
    q = np.full((1, 101), 1008, np.int16)
    valid = np.ones_like(q, bool)
    for value, invalid, expected in ((65.5, 34, [True, False]), (65.5, 35, [False, True]),
                                    (64.5, 35, [True, True])):
        q[0, 100] = int(value*16)
        vr = valid.copy()
        vr[0, invalid] = False
        test, _ = apply_masks(q, valid, vr)
        check([np.isfinite(z[0, 100]) for z in test] == expected, "取整反例")
    # 逐个验证 1/16 px 格上全部搜索标签和两份原公式。
    q = np.arange(64*16, 368*16, dtype=np.int16)[None]
    x = np.arange(q.shape[1])
    u, v = addresses(q)
    check(np.array_equal(u, np.floor(x - q / 16 + .5)), "E046 取整")
    check(np.array_equal(v, x - np.rint(q / 16)), "R288 取整")
    return r


def station(paths, locks, s, cache):
    base, _, prev, newlock = locks
    recorded = newlock["stations"][s]
    sources = read(REC / "E044/predictions.json")["views"]
    rows = []
    for lamp in ("30", "270"):
        k = s + "_" + lamp
        expected = base["views"][k]["input_sha256"]
        check(sources[k]["input_sha256"] == expected, "E042 和 E044 来源")
        with verified(paths[0] / "inputs" / (k + ".npz"), expected) as f:
            rows.append(dict(f))
    for k in ("valid_left", "valid_right", "K", "baseline_m", "roi"):
        same(rows[0][k], rows[1][k], k)
    fb = rows[0]["K"][0, 0] * rows[0]["baseline_m"]
    check(fb == prev["stations"][s]["fb"], "焦距与基线")
    arrays = [np.stack([r[k] for r in rows])
              for k in ("left", "right", "valid_left", "valid_right")]
    vl, vr = new._check(*arrays)
    check(vl.shape == SHAPE, "输入宽高")
    raw, f, ties, gray = run_pair(arrays[:2], vl, vr)
    j = get_j(paths, locks, s)
    same(j, f["127F"], "旧 J")
    diff = compare(j, f["31R"])
    stat = dict(changed=diff["changed"], common=diff["common"],
                missing=diff["only_first"] + diff["only_second"])
    check(stat == recorded["joint_compare"], "E060 全幅原记录")
    band = np.zeros(SHAPE[0], bool)
    for idx, _, joint, *_ in strips(paths, locks, s, j):
        same(joint, f["31R"][idx], "E060 joint 条带")
        band[idx] = True
    with (cache / (s + ".npy")).open("xb") as output_file:
        np.save(output_file, f["31R"], allow_pickle=False)
    pairs = (("127F", "31R"), ("127F", "31F"), ("31F", "31R"),
             ("127F", "127R"), ("127R", "31R"))
    return dict(gray_sha256=gray, raw_sha256={k: digest(v) for k, v in raw.items()},
                output_sha256={k: digest(v) for k, v in f.items()},
                valid_left_distinct_landings=ties,
                raw=compare(output(raw[127]), output(raw[31])),
                full={a + "_" + b: compare(f[a], f[b]) for a, b in pairs},
                strips=compare(j[band], f["31R"][band]),
                full_roi=inside(j, f["31R"], rows[0]["roi"]),
                strips_roi=inside(j, f["31R"], rows[0]["roi"] & band[:, None]))


def main(args):
    case = synthetic()
    if args == ["--test"]:
        print(case)
        return
    paths = list(map(Path, args[:4]))
    cache = Path(args[4]).resolve()
    check(cache.is_relative_to((ROOT / "local").resolve()), "全幅数组只存本机 local")
    cache.mkdir(parents=True, exist_ok=False)
    locks, sig = manifests(paths)
    for meta in (locks[0], locks[1], locks[3]["settings"]):
        check(meta["opencv"] == cv.__version__ and meta["numpy"] == np.__version__, "版本")
    sig.update(hashes([HERE / p for p in ("PLAN.md", "BEFORE_Q.md", "inputs316.py", "parity.py")] +
                      [Path(old.__file__), Path(old.__file__).with_name("registration.py"),
                       Path(new.__file__), ROOT / "05_算法代码/paired_light/trial60.py"]))
    result = dict(signatures=sig, parameters=PARAMS, numpy=np.__version__,
                  opencv=cv.__version__, synthetic=case, stations={})
    for site in "ABC":
        record = station(paths, locks, site, cache)
        print(site, record["full"]["127F_31R"], record["strips"], flush=True)
        result["stations"][site] = record
    save(result, Path(args[5]))


if __name__ == "__main__":
    if len(sys.argv) != 7 and sys.argv[1:] != ["--test"]:
        sys.exit("--test 或 E042_RUN E046_PRED E059_RUN E060_RUN LOCAL_CACHE OUT_JSON")
    main(sys.argv[1:])
