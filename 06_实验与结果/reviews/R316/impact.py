"""读入 R316 锁定的预测与 E042 评分包，核对 R278 双读图分区及 E060 分母。"""
import csv
from hashlib import sha256
from pathlib import Path
import sys

from inputs316 import (HERE, REC, ROOT, SHAPE, check, count, get_j, hashes, manifests,
                       np, read, same, save, sha, strips, verified)

LABELS = HERE.parent / "R278"
sys.path.insert(0, str(LABELS))
import terrain278

PRED = HERE / "predictions.json"
SCORES = REC / "E042/scores.json"
REGIONS = LABELS / "signatures.json"
LOCK = "ad8995880fff313521133847012d37c74a3169c2d4d409b2dfb4c30fd322e31a"


def digest(a):
    return sha256(np.ascontiguousarray(a)).hexdigest()


def measures(mask, err):
    vals = err[mask]
    check(np.isfinite(vals).all(), "未评分深度")
    return [count(mask), count(vals > 1), float(vals.mean()*1000) if vals.size else None]


def evaluate(paths, locks, cache, reference, s):
    # 复用预测阶段整幅原生输出，不重算双目、不改变 M。E060 原包再逐带比一次。
    j = get_j(paths, locks, s)
    joint = np.load(cache / (s + ".npy"), allow_pickle=False)
    signatures = read(PRED)["stations"][s]["output_sha256"]
    for a, k in ((j, "127F"), (joint, "31R")):
        check(a.shape == SHAPE and a.dtype == np.float32 and digest(a) == signatures[k], k)
    band = np.zeros(SHAPE[0], bool)
    fallback = np.full(SHAPE, np.nan)
    raw, depth = [], []
    for lamp in ("30", "270"):
        k = s + "_" + lamp
        name = paths[0] / "predictions" / (k + ".npz")
        with verified(name, locks[0]["views"][k]["prediction_sha256"]) as pkt:
            raw.append(pkt["disparity_px"].astype(float))
            depth.append(pkt["depth_m"].astype(float))
    for row, _, arm, d0, d1, m in strips(paths, locks, s, j):
        same(joint[row], arm, "joint 条带")
        same(raw[0][row], d0, "30° 原解")
        same(raw[1][row], d1, "270° 原解")
        band[row] = True
        fallback[row] = m

    sc = read(SCORES)[s]
    with verified(reference / (s + ".npz"), sc["reference_sha256"]) as f:
        q = f["q"].astype(bool)
        truth = f["depth_m"].astype(float)
    check(q.shape == SHAPE and count(q) == sc["q"] and np.isfinite(truth[q]).all(), "Q")
    key = s + "_30"
    with verified(paths[0] / "inputs" / (key + ".npz"),
                  locks[0]["views"][key]["input_sha256"]) as f:
        check(not np.any(q & ~f["roi"]), "Q 越出原矩形")
    areas = terrain278.masks(s)
    for k in ("lower", "upper"):
        check(digest(areas[k]) == read(REGIONS)["stations"][s]["views"]["full"]["sha256"][k],
              "R278 " + k)
    fb = locks[3]["stations"][s]["fb"]

    def error(d):
        # 原 d 命中时按 E060 使用原始包深度，避免舍入改变边界分类。
        z = fb / d.astype(float)
        for src, saved in zip(raw, depth):
            np.copyto(z, saved, where=d == src)
        return abs(z - truth)

    def pair(a, b):
        return np.isfinite(a), np.isfinite(b), np.isfinite(a) & np.isfinite(b) & (a != b)

    vj, vjoint, different = pair(j, joint)
    ej, ejoint = error(j), error(joint)
    # 实拍预测已锁定，条带 T 内无差异。只要 Q 中有变化就中止并要求另报分层。
    strips_q = band[:, None] & q
    check(not np.any(strips_q & ((vj ^ vjoint) | different)), "条带 Q 变化，须另报分层")
    fixed_j = np.where(vj, j, fallback)
    fixed_joint = np.where(vjoint, joint, fallback)
    same(fixed_j[strips_q], fixed_joint[strips_q], "条带 Q 上回退后输出")
    filled = error(fixed_joint)
    d0, d1 = map(np.isfinite, raw)
    union = d0 | d1
    rows = []
    for area, domain in (("lower", q & areas["lower"]), ("full", q), ("upper", q & areas["upper"])):
        strip = domain & band[:, None]
        for start, use in (("frame_Q", domain), ("strips_Q", strip), ("U", strip & union),
                           ("30", strip & d0), ("270", strip & d1)):
            shared = use & vj & vjoint
            r = [s, area, start, count(use), count(use & vj & ~vjoint),
                 count(use & vjoint & ~vj), count(use & different)]
            r += measures(use & vj, ej) + measures(use & vjoint, ejoint)
            r += measures(shared, ej) + measures(shared, ejoint)
            r += measures(use, filled) if start in ("U", "30", "270") else [None]*3
            rows.append(r)
    return rows


def main(args):
    paths = list(map(Path, args[:4]))
    cache, reference, out = map(Path, args[4:])
    check(sha(PRED) == LOCK, "R316 锁")
    for name, sig in read(PRED)["signatures"].items():
        check(sha(ROOT / name) == sig, name)
    for name in ("terrain278.py", "reader1.json", "reader2.json"):
        check(sha(LABELS / name) == read(REGIONS)["files"][name], name)
    locks, _ = manifests(paths)
    rows = []
    for s in "ABC":
        rows += evaluate(paths, locks, cache, reference, s)
        print(s, rows[-10][:7], rows[-8][:7], flush=True)
    check(sum(r[3] for r in rows if r[1] == "full" and r[2] in ("30", "270")) == 1420202,
          "六对原分母")
    check(all(r[4:7] == [0, 0, 0] for r in rows), "Q 出现差异，须重新核查")
    cols = ["station", "area", "start", "n", "only_J", "only_joint", "changed"]
    cols += [arm + "_" + k for arm in ("J", "joint", "common_J", "common_joint", "fixed_both")
             for k in ("n", "gross", "mae_mm")]
    with out.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(cols)
        writer.writerows(rows)
    meta = hashes([Path(__file__), PRED, SCORES, REGIONS])
    save(dict(signatures=meta, csv_sha256=sha(out)), out.with_suffix(".json"))


if __name__ == "__main__":
    if len(sys.argv) != 8:
        sys.exit("E042_RUN E046_PRED E059_RUN E060_RUN LOCAL_CACHE E042_EVAL OUT_CSV")
    main(sys.argv[1:])
