"""仅从公开 E027 档案取数。重建一景，核对原始预测、逐景评分与权重。"""
import csv
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PUB = HERE.parent / "replication/E027"
RECORD = HERE.parent / "records/E027"
MANIFEST = "31c01bc9f05579d06b1c80f548d382ee7be11c878eb3be3151cc5485cce66023"
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "OMP_THREAD_LIMIT",
             "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"
os.environ.update(MKL_CBWR="AVX2", MKL_DYNAMIC="FALSE")
sys.path.insert(0, str(PUB))
import archive27
import custody27 as owner
import predict27
import score27
from score26 import detrend, table
from shape import _detail
import numpy as np

FAMILIES = ("crater", "rim", "rough")
REGIMES = ("middle", "stress")
STEP = 1.5
COORD = STEP * np.arange(-32, 33)
CORE = np.flatnonzero(abs(COORD) <= 12)


def digest(b):
    return sha256(b).hexdigest()


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def archive():
    """固定原清单，沿用项目的输入、输出、分片、签收和角色核验。"""
    check(digest((RECORD / "manifest.json").read_bytes()) == MANIFEST, "E027 manifest")
    files = archive27.archive()
    ledgers = {key: (PUB / (key + ".json")).read_bytes()
               for key in ("commitment", "input", "prediction", "reveal")}
    master = bytes.fromhex(json.loads(ledgers["reveal"])["master"])
    owner.pinned()
    check(owner.commitment(master, False) == ledgers["commitment"], "seed commitment")
    check(owner.disclosure(master, ledgers["prediction"]) == ledgers["reveal"], "disclosure")
    check(json.loads(ledgers["prediction"])["input"] == digest(ledgers["input"]), "input link")
    return files, ledgers, master


def read_csv(raw):
    return list(csv.DictReader(StringIO(raw.decode("utf8"))))


def paired(rows, summary):
    """从同景读数重算判据。状态按停步、更新未达标、有效未衰减、有效且衰减编码。"""
    pairs = {(r["case"], r["method"]): r for r in rows}
    check(len(pairs) == len(rows) == 3072, "duplicate score key")
    cells = np.full((6, 64), -1, dtype=int)
    losses = []
    for i in range(768):
        case = f"{i:04d}"
        p, f = pairs[case, "plane"], pairs[case, "full"]
        group, family, regime = int(f["group"]), f["family"], f["regime"]
        check(all(p[k] == f[k] for k in ("group", "family", "regime", "a")), "pair " + case)
        gains = [float(p[k]) - float(f[k]) for k in "hd"]
        a, b0, b1 = float(f["a"]), float(p["b"]), float(f["b"])
        good = all(g > 1e-8 and g >= .01 * float(p[k]) for k, g in zip("hd", gains))
        loss = 0 <= b1 < b0 <= a and (b1 - a)**2 - (b0 - a)**2 > 1e-8
        check([*gains, b1 - b0] == [float(f[k]) for k in ("gain_h", "gain_d", "B_gain_m")]
              and [good, loss, good and loss] == [int(f[k]) for k in ("useful", "strict", "lossy")],
              "unrounded metrics " + case)
        if family not in FAMILIES or regime not in REGIMES:
            continue
        row = 2 * FAMILIES.index(family) + REGIMES.index(regime)
        check(0 <= group < 64 and cells[row, group] == -1, "duplicate cell")
        cells[row, group] = 3 if good and loss else 2 if good else int(f["action"])
        if good and loss:
            losses.append((b0 - b1, case))
    stats = summary["relief"]["full"]
    check(np.all(cells >= 0) and all(int((cells >= j).sum()) == stats[k]
          for j, k in enumerate(("n", "action", "useful", "lossy"))), "fixed denominators")
    for j, row in enumerate(cells):
        layer = summary["details"][REGIMES[j % 2]][FAMILIES[j // 2]]["full"]
        check(all(int((row >= k).sum()) == layer[key]
                  for k, key in enumerate(("n", "action", "useful", "lossy"))), "layer counts")
    losses.sort()
    rank = (len(losses) + 1) // 2
    case = losses[rank - 1][1]
    check(case == "0658" and len(losses) == 83 and cells[0, 31] == 3, "median selection")
    return case, cells, rank


def replay(case, ledgers, master, files):
    """释放其余输入后，只运行被选景的原预测器，不启动任何保管任务。"""
    batch = owner.inputs(master, False)
    facts = {k: digest(v[3]) for k, v in batch.items()}
    check(owner.encode(dict(id="E027", commitment=digest(ledgers["commitment"]), files=facts))
          == ledgers["input"], "768 input digests")
    sig, group, scene, raw = batch[case]
    del batch
    check((group, scene["family"], scene["regime"]) == (31, "crater", "middle"), "scene identity")
    payload = predict27.infer(raw)
    check(digest(payload) == json.loads(ledgers["prediction"])["files"][case], "prediction digest")
    scores, weights = score27.scene(case, group, scene, payload)
    for name, values in (("scenes.csv", scores), ("weights.csv", weights)):
        subset = [r for r in read_csv(files[name]) if r["case"] == case]
        check(table(values) == table(subset), "selected rows " + name)
    out, _ = predict27.unpack(payload)
    arrays = np.stack([scene["x"], out["plane"], out["full"]])
    source = dict(input_sha256=sig, prediction_sha256=digest(payload),
                  array_f64le_c_sha256={k: digest(z.astype("<f8").tobytes())
                                        for k, z in zip(("truth", "plane", "full"), arrays)})
    return arrays, scores[:2], source


def contributions(arrays, scores):
    """按 R105 原顺序分回 61² 个窗，单位 µm，每窗用同一个全景归一化量。"""
    u, uu, _ = _detail(arrays[0])
    unit = u / np.sqrt(uu)
    terms = []
    for z, r in zip(arrays[1:], scores):
        v, _, scale = _detail(z)
        part = (unit * (scale * v)).reshape(61, 61, 25).sum(axis=2)
        check(abs(part.sum() - r["b"]) < 1e-14, "window sum " + r["method"])
        terms.append(part)
    delta = (terms[1] - terms[0]) * 1e6
    check(abs(delta.sum() / 1e6 - scores[1]["B_gain_m"]) < 1e-14, "window sum ΔB")
    return delta


def collect():
    files, ledgers, master = archive()
    rows = read_csv(files["scenes.csv"])
    case, cells, rank = paired(rows, json.loads(files["summary.json"]))
    arrays, scores, source = replay(case, ledgers, master, files)
    delta = contributions(arrays, scores)
    x = arrays[0]
    row = int(CORE[np.ptp(x[np.ix_(CORE, CORE)], axis=1).argmax()])
    profiles = detrend(arrays)[:, row]
    errors = detrend(arrays[1:] - x)
    p, f = scores
    np.testing.assert_allclose((errors**2).mean(axis=(1, 2)), [p["h"], f["h"]], atol=1e-15, rtol=0)
    np.testing.assert_allclose(profiles[1:] - profiles[0], errors[:, row], atol=1e-14, rtol=0)
    counts = dict(zip(("stopped", "moved_not_useful", "useful_other", "useful_lossy"),
                      np.bincount(cells.ravel()).tolist()))
    record = dict(experiment="E027", split="evaluation", kind="simulation",
                  manifest="../records/E027/manifest.json", manifest_sha256=MANIFEST,
                  tables="../replication/E027/tables/tables.json",
                  ledgers_sha256={name + ".json": digest(raw) for name, raw in ledgers.items()},
                  scores_sha256=json.loads(files["receipt.json"])["files"],
                  sample=dict(groups=64, families=FAMILIES, regimes=REGIMES, counts=counts,
                              rank_by_increasing_B_loss=rank, case=case, group=f["group"],
                              family=f["family"], regime=f["regime"], **source),
                  grid=dict(step_m=STEP, origin_ij=[32, 32], row_axis="S", col_axis="E",
                            profile_row=row, south_m=COORD[row], zoom_cols=[int(CORE[0]), int(CORE[-1])]),
                  units=dict(h="m²", d="m²", a="m", b="m", c="m", p="m²", l="m²"),
                  metrics={r["method"]: {k: r[k] for k in "hdabcpl"} for r in scores},
                  change_percent={k: 100 * (f[k] - p[k]) / p[k] for k in "hdbl"},
                  change_B_mm=1000 * (f["b"] - p["b"]),
                  window_delta_B_um=dict(size=5, centers_ij=[2, 62], count=delta.size,
                                         sum=float(delta.sum()), positive_sum=float(delta[delta > 0].sum()),
                                         negative_sum=float(delta[delta < 0].sum()),
                                         f64le_c_sha256=digest(delta.astype("<f8").tobytes())))
    samples = [dict(east_m=e, south_m=COORD[row], truth_m=t, plane_m=b, full_m=v,
                    zoom=int(abs(e) <= 12)) for e, (t, b, v) in zip(COORD, profiles.T)]
    windows = [dict(east_m=COORD[j+2], south_m=COORD[i+2], delta_B_um=value)
               for (i, j), value in np.ndenumerate(delta)]
    data = {"profile.csv": table(samples), "windows.csv": table(windows)}
    record["derived_sha256"] = {k: digest(v) for k, v in data.items()}
    data["source.json"] = (json.dumps(record, indent=2, allow_nan=False, ensure_ascii=False) + "\n").encode()
    return record, cells, x, errors, delta, profiles, data
