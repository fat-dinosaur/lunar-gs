"""R392 无标签预测差。只在已经封存的 DGR 读出上查执行作用，不加载评价资料。"""
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"05_算法代码/ellipsoid_gs"))
import train80_core as u
from train80_core import np, sha, load, arrays, need, write, N
from verify80 import channels, compare

HERE = Path(__file__).resolve().parent


def span(values):
    return [float(fn(values)) for fn in (min, np.mean, max)] if len(values) else []


def effects(root, doc, role, writer):
    rows = sorted([a for a in load(root/"cpu"/role/"trace.json") if a["reason"] == "birth"],
                  key=lambda r: r["order"])
    tag = "keepA" if role == "keep" else doc["mapping"][role]
    source = arrays(root/"cpu"/role/"state.npz")
    first = arrays(root/role/"init_weights.npz")
    eye = arrays(root/"cpu"/role/"cpu.npz")
    prior = eye["visibility"][N:]
    initial = channels(root/role, "init")
    cpu = [{t: eye[t][i] for t in ("image", "alpha", "z")} for i in range(2)]
    need(np.array_equal(first["id"], source["id"][N:]), "new field ids")
    runs = []
    for b in range(len(doc["orders"])):
        sub = root/f"b{b}_{tag}"
        w = arrays(sub/"final_weights.npz")
        need(np.array_equal(w["id"], first["id"]), "final ids")
        state = arrays(sub/"final_reload.npz")
        origin = arrays(root/role/"init_reload.npz")
        w["from_init_mm"] = 1000.*np.linalg.norm(
            state["xyz"][N:].astype(float)-origin["xyz"][N:], axis=1)
        runs.append(w)
    for i, tr in enumerate(rows):
        key = [role, i, int(first["id"][i]), tr["anchor"], int(first["near"][i])]
        for z in (prior[i], first["direct"][i], first["train"][i],
                  first["isolated"][i], first["share"][i], first["gray_mass"][i]):
            key.extend(float(t) for t in z)
        key.append(float(first["shift_mm"][i]))
        if runs:
            key += [sum(int((w["share"][i] >= .5).all()) for w in runs)]
            key += [sum(int((w[t][i] > 0).all()) for w in runs) for t in ("direct", "train")]
            key += span([w["from_init_mm"][i] for w in runs])
            for t in ("direct", "train", "share"):
                key.extend(np.mean([w[t][i] for w in runs], axis=0).tolist())
        writer.writerow(key)
    result = dict(count=len(rows), cpu_to_dgr=compare(cpu, initial),
                  fraction_changed=int(np.count_nonzero((prior >= .5).all(1) != (first["share"] >= .5).all(1))),
                  no_near_half=int((~first["near"] & (first["share"] >= .5).all(1)).sum()),
                  nonpositive_train=int(((first["train"] <= 0).any(1)).sum()),
                  max_share_gap=float(abs(prior-first["share"]).max(initial=0.)))
    if runs:
        for t in ("direct", "train", "share"):
            hit = np.stack([(w[t] >= .5 if t == "share" else w[t] > 0).all(1) for w in runs])
            result[t] = dict(count=hit.sum(1).tolist(), every=int(hit.all(0).sum()), any=int(hit.any(0).sum()))
        result["mm_from_init"] = span(np.concatenate([w["from_init_mm"] for w in runs]))
    return result


def run(root):
    need(sha(root/"predictions.json") == sha(u.PUBLIC), "archive")
    doc = load(u.PUBLIC)
    need(all(sha(root/n) == h for n, h in doc["files"].items()), "files")
    head = ["role", "order", "id", "anchor", "near_init"]
    head += [name+"_"+t for name in ("cpu_share", "mass", "loss_mass", "isolated", "share", "gray_mass")
             for t in ("L", "R")]
    head += ["encode_shift_mm"]
    if doc["orders"]:
        head += ["end_half_blocks", "end_positive_blocks", "end_train_blocks",
                 "from_init_min_mm", "from_init_mean_mm", "from_init_max_mm"]
        head += [name+"_"+t for name in ("end_mean_mass", "end_mean_loss_mass", "end_mean_share")
                 for t in ("L", "R")]
    result = {}
    with (HERE/"new.csv").open("x", encoding="utf8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(head)
        for role in u.ROLES:
            result[role] = effects(root, doc, role, writer)
    checks = []
    total_ns = 0
    for b, order in enumerate(doc["orders"]):
        chain = load(root/f"b{b}.json")
        total_ns += chain["end_ns"]-chain["start_ns"]
        for arm in order:
            checks.append(load(root/f"b{b}_{arm}"/"complete.json"))
    report = dict(sha256=sha(u.PUBLIC), rows_sha256=sha(HERE/"new.csv"), roles=result,
                  runs=len(checks), block_seconds=total_ns/1.e9,
                  train_io_seconds=sum(run["seconds"] for block in doc["blocks"]
                                       for run in block["stats"].values()),
                  end_physical_min=np.min([x["physical"] for x in checks], axis=0).tolist() if checks else [],
                  end_physical_max=np.max([x["physical"] for x in checks], axis=0).tolist() if checks else [],
                  peak_reserved_MiB=max((x["peak_reserved_MiB"] for x in checks), default=None),
                  peak_allocated_MiB=max((x["peak_allocated_MiB"] for x in checks), default=None),
                  peak_working_MiB=max((x["peak_working_MiB"] for x in checks), default=None),
                  bytes=sum((root/key).stat().st_size for key in doc["files"])+(root/"predictions.json").stat().st_size)
    write(HERE/"effects.json", report)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
