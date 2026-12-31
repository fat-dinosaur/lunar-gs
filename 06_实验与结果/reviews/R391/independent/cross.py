"""R391 独立复算。无参数仅跑内存反例。实件与参考分别待授权。"""
import argparse
import hashlib
import io
import json
import math
import struct
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = ("sparse", "swap", "nearest", "row", "repeat")
GATES = ("half", "positive")
SHAPE = (384, 512)
BAD = -3360


def check(test, label):
    if not test:
        raise ValueError(label)


def digest(stream, expected):
    check(hashlib.file_digest(stream, "sha256").hexdigest() == expected, "sha256")
    stream.seek(0)


def rect(f, wh=(2880, 1988), box=(1184, 802, 1696, 1186)):
    """逐行从文件头定位，仅读取框内浮点。box 参数用于内存反例。"""
    check(f.readline(32).strip() == b"Pf", "Pf")
    check(tuple(map(int, f.readline(64).split())) == wh, "size")
    scale = float(f.readline(64))
    check(math.isfinite(scale) and scale != 0, "scale")
    w, h = wh
    l, t, r, b = box
    check(0 <= l < r <= w and 0 <= t < b <= h, "crop")
    start = f.tell()
    check(f.seek(0, 2) == start + 4*w*h, "length")
    row = struct.Struct(("<" if scale < 0 else ">") + str(r-l) + "f")
    d = np.empty((b-t, r-l))
    for j in range(t, b):
        f.seek(start + 4*((h-j-1)*w + l))
        d[j-t] = row.unpack(f.read(row.size))
    check(not np.isnan(d).any(), "NaN")
    check(not np.isneginf(d).any(), "-inf")
    check(np.all(d > -209.059), "D<=0")
    d[np.isposinf(d)] = np.nan
    return d


def depth(d):
    # f(px) × B(mm)，六位小数的乘积用整数合并。
    return 733423.523692 / (d + 209.059)


def construct(code):
    """整格穷举最近列，再用该列最近行。平局按列、行从小到大。"""
    h, w = code.shape
    ok = code != BAD
    check(ok.any() and np.all((-209*16 <= code[ok]) & (code[ok] <= 1166*16)), "code")
    ids = np.arange(code.size).reshape(code.shape)
    sparse = np.where(ok, ids, -1)
    x = np.arange(w, dtype=np.int32)
    y = np.arange(h, dtype=np.int32)
    dx2 = (x[:, None] - x)**2
    nearest = np.empty_like(ids)
    row = np.empty_like(ids)
    linear = np.empty_like(code, dtype=float)
    for i in range(h):
        dy2 = np.where(ok, ((i-y)**2)[:, None], h*h + w*w)
        j = dy2.argmin(axis=0)
        k = (dx2 + dy2[j, x]).argmin(axis=1)
        nearest[i] = ids[j[k], k]
        good = x[ok[i]]
        if good.size:
            lo = good[np.maximum(np.searchsorted(good, x, "right")-1, 0)]
            hi = good[np.minimum(np.searchsorted(good, x), len(good)-1)]
            row[i] = ids[i, np.where(code[i, lo] <= code[i, hi], lo, hi)]
            linear[i] = np.interp(x, good, code[i, good])
        else:
            row[i] = nearest[i]
            linear[i] = code.ravel()[nearest[i]]
    # 逐供者找距离最大、同距时地址最小的缺口，未分到缺口则保持。
    holes = ids[~ok]
    orig = nearest[~ok]
    sep = (holes//w-orig//w)**2 + (holes%w-orig%w)**2
    far = np.zeros(code.size, dtype=int)
    np.maximum.at(far, orig, sep)
    dest = np.full(code.size, code.size, dtype=int)
    hit = sep == far[orig]
    np.minimum.at(dest, orig[hit], holes[hit])
    moved = np.flatnonzero(far)
    swap = sparse.copy()
    swap.flat[moved] = -1
    swap.flat[dest[moved]] = moved
    return dict(sparse=sparse, swap=swap, nearest=nearest, row=row, repeat=nearest), linear/16.


def read_arrays(path, pin, *fields):
    check(not path.is_symlink(), "symlink")
    with path.open("rb") as f:
        digest(f, pin)
        with np.load(f, allow_pickle=False) as z:
            return tuple(z[k] for k in fields)


def views(alpha, z):
    check(np.isfinite(alpha).all() and np.isfinite(z).all(), "view")
    check(((alpha >= 0) & (alpha <= 1)).all(), "alpha range")
    return {g: np.where(mask & (z > 0), z.astype(float)*1000, np.nan)
            for g, mask in zip(GATES, (alpha >= .5, alpha > 1e-6), strict=True)}


def predictions(root):
    pub = HERE.parents[1] / "R387" / "manifest.json"
    with pub.open("rb") as f:
        digest(f, "528b764ae30ff5dcee85dbfaf661691f206cb19c7e456c8aed80e9c326ed37a8")
        lock = json.load(f)
    with (pub.parent/"results.json").open("rb") as f:
        # 公开汇总按 R387/verify.py 删除相机并合并成本，与封存同名文件不同。
        digest(f, "18ac9a5648bf82d16327fd660b0e6c8b0a014b3659476bd2a1eaec4649e11d50")
        published = json.load(f)["rows"]
    code, = read_arrays(root/"R384/proposals.npz", lock["inputs"]["proposals"], "code16")
    check(code.shape == SHAPE and code.dtype == np.int16, "left proposal")
    old = code != BAD
    check(old.sum() == 50836 and (code[old] <= 0).sum() == 529, "native d")
    maps, linear = construct(code)
    direct = {"linear": depth(linear)}
    out = {g: {} for g in GATES}
    for arm in ARMS:
        def read(filename, *fields):
            key = arm + "/" + filename + ".npz"
            return read_arrays(root/"R387"/key, lock["files"][key], *fields)
        source, = read("providers", "source")
        check(source.dtype.kind in "iu" and source.shape in (SHAPE, (code.size,)), "source")
        check(np.array_equal(source.ravel(), maps[arm].ravel()), "provider " + arm)
        if arm != "repeat":
            idx = maps[arm]
            direct[arm] = depth(np.where(idx >= 0, code.ravel()[idx]/16., np.nan))
        for stage in ("initial", "final"):
            a, z = read(stage+"_left", "alpha", "z")
            check(a.shape == z.shape == (432, 2880), "left band")
            cut = np.s_[802-768:1186-768, 1184:1696]
            for g, plane in views(a[cut], z[cut]).items():
                for group, region in (("prior", old), ("rest", ~old)):
                    expected = published[arm][stage]["eyes"][0][group][g]
                    check(np.isfinite(plane[region]).sum() == expected, "published coverage")
                out[g][arm+"_"+stage] = plane
    for table in out.values():
        table.update(direct)
        check(np.array_equal(table["nearest_initial"], table["repeat_initial"],
                             equal_nan=True), "restart")
    return old, out


def count(p, r, groups, edge=False):
    valid = np.isfinite(r)
    ans = np.isfinite(p)
    delta = abs(p-r)
    rows = {}
    for name, domain in groups.items():
        use = domain & valid
        both = use & ans
        n, b = int(use.sum()), int(both.sum())
        cost = np.minimum(delta[both], 100.).sum(dtype=np.float64) + 100*(n-b)
        row = dict(size=int(domain.sum()), ref=n, covered=int((domain & ans).sum()),
                   answered=b, missed=n-b, pass10=int((both & (delta <= 10)).sum()),
                   cap100_mm=float(cost/n) if n else None)
        if edge:
            row["wrong_sign"] = int((both & (abs(r) > 10) & (p*r <= 0)).sum())
        rows[name] = row
    return rows


def summary(old, table, ref):
    all_px = np.ones_like(old)
    a, b = old[:, :-4], old[:, 4:]
    groups = dict(all=all_px, O=old, H=~old)
    edges = dict(all=all_px[:, :-4], OO=a & b, HH=~a & ~b, mixed=a ^ b)
    def dx(z):
        return z[:, 4:]-z[:, :-4]
    r4 = dx(ref)
    def ok(p):
        return (~old) & (abs(p-ref) <= 10)
    result = {}
    for name, p in table.items():
        result[name] = dict(points=count(p, ref, groups),
                            horizontal4=count(dx(p), r4, edges, True))
    pairs = {}
    for name in ("nearest_final", "repeat_final", "row_final"):
        against = ("nearest", "row", "linear", name.replace("final", "initial"))
        if name == "nearest_final":
            against += ("repeat_final",)
        for baseline in against:
            before, after = ok(table[baseline]), ok(table[name])
            pairs[baseline+"->"+name] = dict(H_gain=int((after & ~before).sum()),
                                             H_loss=int((before & ~after).sum()))
    return dict(stats=result, pairs=pairs)


def trial():
    def rejects(call):
        try:
            call()
        except ValueError:
            return
        raise AssertionError("invalid input accepted")

    for order, scale in (("<", b"-2"), (">", b"0.25")):
        # 外边界故意填 NaN，不得连带解码。文件首行对应图的末行。
        def sample(v):
            values = [math.nan]*6 + [math.nan, 1, -209, .5, 6, math.nan,
                                     math.nan, 0, -1, math.inf, v, math.nan] + [math.nan]*6
            return b"Pf\n6 4\n"+scale+b"\n"+struct.pack(order+"24f", *values)
        def parse(blob):
            return rect(io.BytesIO(blob), (6, 4), (1, 1, 5, 3))
        np.testing.assert_equal(parse(sample(2)), [[0, -1, np.nan, 2], [1, -209, .5, 6]])
        for blob in (sample(math.nan), sample(-math.inf), sample(-210), sample(2)[:-1],
                     sample(2)+b"\0", sample(2).replace(b"6 4", b"4 6"),
                     sample(2).replace(b"Pf", b"PF"), sample(2).replace(scale+b"\n", b"0\n", 1)):
            rejects(lambda: parse(blob))
    check(abs(depth(0.) - 4161.221*176.252/209.059) < 1e-10, "offset")
    check(depth(-1.) > depth(0.) > depth(1.), "d direction")
    code = np.full((3, 5), BAD)
    code[0, [0, 4]] = [0, -16]
    maps, interp = construct(code)
    np.testing.assert_equal(interp, [[0, -.25, -.5, -.75, -1], [0]*3+[-1]*2, [0]*3+[-1]*2])
    np.testing.assert_equal(maps["row"][0], [0, 4, 4, 4, 4])
    np.testing.assert_equal(np.flatnonzero(maps["swap"] >= 0), [12, 13])
    diag, _ = construct(np.array([[BAD, 0], [16, BAD]]))
    check(diag["nearest"][0, 0] == 2, "column first tie")
    # 3×3 非空支持的 511 种组合，逐点枚举交叉检查距离与搬运的平局。
    yy, xx = np.indices((3, 3))
    def dist(i, j):
        return (i%3-j%3)**2 + (i//3-j//3)**2
    for mask in range(1, 512):
        tiny = np.where((mask >> (3*yy+xx)) & 1, (3*yy+xx)*16, BAD)
        how, _ = construct(tiny)
        orig = np.flatnonzero(tiny != BAD)
        expect = [min(orig, key=lambda j: (dist(i, j), j%3, j//3)) for i in range(9)]
        check(how["nearest"].ravel().tolist() == expect, "tiny nearest")
        swapped = [-1]*9
        for j in orig:
            dest = max((i for i in range(9) if expect[i] == j), key=lambda i: (dist(i, j), -i))
            swapped[dest] = j
        check(how["swap"].ravel().tolist() == swapped, "tiny swap")
    p = views(np.array([.5, .499, 1e-6, .8]), np.array([1., 2., 3., 0.]))
    np.testing.assert_equal(p["half"], [1000., np.nan, np.nan, np.nan])
    np.testing.assert_equal(p["positive"], [1000., 2000., np.nan, np.nan])
    row = count(np.array([20, np.nan, 500, 0, 4, -2.]), np.array([10, 30, 50, -20, np.nan, 5]),
                {"a": np.ones(6, bool)}, True)["a"]
    check(row == dict(size=6, ref=5, covered=5, answered=4, missed=1, pass10=2,
                      cap100_mm=237/5, wrong_sign=1), "denominator")
    ref = np.array([[20., 40., 5., 4., 0., 10., np.nan]])
    fake = np.array([[10., 15., 5., 4., 10., np.nan, 11.]])
    planes = {k: fake for a in ARMS for k in (a, a+"_initial", a+"_final")}
    planes.update(linear=ref, nearest_final=ref)
    t = summary(np.zeros_like(ref, bool), planes, ref)
    h4 = t["stats"]["row"]["horizontal4"]["all"]
    check((h4["ref"], h4["answered"], h4["wrong_sign"], h4["cap100_mm"]) ==
          (2, 1, 1, 60.), "both endpoints")
    check(t["pairs"]["row->nearest_final"] == {"H_gain": 2, "H_loss": 0}, "flips")


def run(root, released, pfm_hash):
    old, tables = predictions(root)
    receipt = {g: {k: dict(coverage=int(np.isfinite(z).sum()),
                           sha256_f64le=hashlib.sha256(z.astype("<f8").tobytes()).hexdigest())
                   for k, z in table.items()} for g, table in tables.items()}
    prior = HERE/"precheck.json"
    if released is None:
        path, result = prior, receipt
    else:
        # 上级明确放行后才可传入两枚摘要。预核不符时不打开参考。
        with prior.open("rb") as stream:
            digest(stream, released)
            check(receipt == json.load(stream), "changed predictions")
        path = HERE/"numbers.json"
        choice = root/"R391/disp0.pfm"
        check(not choice.is_symlink() and not path.exists(), "reference or output")
        with choice.open("rb", buffering=0) as stream:
            digest(stream, pfm_hash)
            ref = depth(rect(stream))
        result = {g: summary(old, table, ref) for g, table in tables.items()}
        result.update(precheck_sha256=released, reference_sha256=pfm_hash)
    with path.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(result, stream, allow_nan=False, separators=(",", ":"))
        stream.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--precheck-sha256")
    cli.add_argument("--reference-sha256")
    args = cli.parse_args()
    trial()
    if args.root is None:
        check(not args.precheck_sha256 and not args.reference_sha256, "no root")
        print("synthetic checks passed")
    else:
        check((args.precheck_sha256 is None) == (args.reference_sha256 is None), "both pins")
        run(args.root, args.precheck_sha256, args.reference_sha256)
