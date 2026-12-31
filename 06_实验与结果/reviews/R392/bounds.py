"""锁后算术核对。核验原生端点及双精度物理回投略越界的原因，保留每个角色。"""
from pathlib import Path
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"05_算法代码/ellipsoid_gs"))
import train80_core as u
from train80_core import c, np, sha, load, need, arrays, read, N
from replay import encode, service
import torch


def run(root):
    service.free(True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    manifest = load(u.PUBLIC)
    need(sha(root/"predictions.json") == sha(u.PUBLIC), "header")
    cfg = manifest["config"]
    k = c.Rig(**cfg["camera"])

    def data(key, fetch=arrays):
        p = root/key
        need(sha(p) == manifest["files"][key], "file")
        return fetch(p)

    def inspect(key, phase):
        initial = phase == "init"
        raw = data("ready/"+key+".npz" if initial else key+"/end.npz")
        prefix = key+"/"+phase
        digital = np.column_stack([raw["p"][:, 2], raw["s"]]).astype(float)
        lo, hi = np.array([48., -11., -11., -11.]), np.array([396., -1.5, -1.5, -1.5])

        def exceed(x):
            return np.maximum(np.maximum(x-hi, lo-x), 0.)

        need(not exceed(digital).any(), "native bounds")
        result = []
        for suffix in ("", "_reload"):
            field = data(prefix+suffix+".npz", read)
            d = k.fx*k.base/field["xyz"][:, 2].astype(float)
            block = np.column_stack([d, np.log(field["scale"].astype(float))])
            diff = exceed(block)
            need(np.array_equal(raw["id"], field["id"]), "rows")
            off = diff > 0
            edge = (digital == lo) | (digital == hi)
            result.append(dict(old=off[:N].sum(0).tolist(), new=off[N:].sum(0).tolist(),
                               max=diff.max(0).tolist(), interior=int((off & ~edge).sum()),
                               native_max=exceed(digital).max(0).tolist()))
        # 独立重建用于读出而非用于训练的第二套五块。
        encoded = encode(k, read(root/(prefix+".npz")))
        p = encoded[0].cpu().numpy()[:, 2]
        scales = encoded[2].cpu().numpy()
        q = np.column_stack([p, scales]).astype(float)
        bad = exceed(q)
        off = np.flatnonzero(bad.any(axis=1))
        result.append(dict(old=(bad[:N] > 0).sum(0).tolist(), new=(bad[N:] > 0).sum(0).tolist(),
                           max=bad.max(0).tolist(), interior=int(((bad > 0) & (digital != lo) &
                                                               (digital != hi)).sum()),
                           native_max=exceed(digital).max(0).tolist(),
                           ids=raw["id"][off].tolist(), d=p[off].tolist()))
        return result

    answer = {}
    for key in u.ROLES:
        initial = inspect(key, "init")
        need(initial[0]["new"] == initial[1]["new"] == [0]*4, "new kernel initial")
        need(initial[0]["old"] == initial[1]["old"] and sum(initial[0]["old"]) == 31, "old axes")
        answer[key] = dict(initial=initial)
    blocks = []
    for b, order in enumerate(manifest["orders"]):
        block = {}
        for job in order:
            tag = f"b{b}_{job}"
            a = inspect(tag, "final")
            block[job] = a
        blocks.append(block)
    for job in manifest["mapping"]:
        real = manifest["mapping"][job]
        final = [block[real] for block in blocks]
        if not final:
            continue
        dst = []
        for eye in range(3):
            records = [a[eye] for a in final]
            desc = {key: np.max([x[key] for x in records], axis=0).tolist()
                    for key in ("old", "new", "max", "native_max")}
            desc["interior"] = sum(x["interior"] for x in records)
            if eye == 2:
                desc["ids"] = [x["ids"] for x in records]
                desc["d"] = [x["d"] for x in records]
            dst.append(desc)
        answer[job] = dict(**answer.get(job, {}), end_max=dst)
    return answer


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), indent=1, allow_nan=False))
