"""R068. Public E019 regeneration only. No solver, scoring or custody entry points."""
from argparse import ArgumentParser
from fractions import Fraction as F
from pathlib import Path
import csv
import hmac
import io
import json
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REP = ROOT/"06_实验与结果"/"replication"/"E019"
RES = ROOT/"06_实验与结果"/"records"/"E019"
sys.path[:0] = [str(x) for x in (HERE, ROOT/"04_月球数据", ROOT/"05_算法代码", ROOT/"01_基础知识")]
from paired_relief import LEVELS, generate
from paired_batch.public import archive, sha, encode
from shape_evidence.outer import _inverse
from certified_patch import scan
from geometry68 import (check, T, P, X, Y, U, V, member, diff, hulls, movement, coupled, worst, disc)

Q = F(1, 4)


def read_csv(p):
    return list(csv.DictReader(io.StringIO(p.read_text("utf8"))))


def data():
    seed = json.loads((REP/"reveal.json").read_bytes())
    check(seed["prediction_sha256"] == sha((REP/"prediction.json").read_bytes()), "prediction")
    master = bytes.fromhex(seed["seed_hex"])
    check(sha(master) == json.loads((REP/"commitment.json").read_bytes())["master_sha256"], "seed")
    def rank(pair):
        g, label = pair
        msg = b"E016/paired_batch/v1/formal/"+g.to_bytes(8, "big")+b"/"+label.encode()
        return hmac.digest(master, msg, "sha256")
    keys = [(g, label) for g in range(64) for label in LEVELS]
    ids = {k: f"{i:04}" for i, k in enumerate(sorted(keys, key=rank), 1)}
    table = [r for r in read_csv(REP/"receipts/trials.csv") if r["method"] == "soft"]
    rows = {(int(r["group"]), r["level"]): r for r in table}
    check(len(rows) == len(table) == 512 and all(ids[k] == rows[k]["case"] for k in keys), "shuffle")
    images, scenes = {}, {}
    for g in range(64):
        for scene in generate(master, g):
            k = (g, scene["level"])
            images[ids[k]] = sha(archive(codes=scene["codes"], initial_m=scene["initial_m"]))
            scenes[k] = scene
    check(sha(encode(images)) == json.loads((REP/"input.json").read_bytes())["images"], "public images")
    return scenes, rows


def ticks(a):
    raw = np.ravel(a)*T
    check(raw == np.round(raw), "nonintegral")
    return raw.astype(np.int32)


def corners(box, z):
    lo, hi = box.envelope_m()
    return ticks(lo)-z, ticks(hi)-z


def infer(codes, z, strong=True, details=None):
    _, radiance = _inverse()(codes)
    original = scan(*radiance, shift_m=("1/16", "1/16"))
    lo, hi = corners(original, z)
    gaps = [(33*y+x, p[1]-int(z[33*y+x]), q[0]-int(z[33*y+x]))
            for y, row in enumerate(original.rows) for x, parts in enumerate(row)
            for p, q in zip(parts, parts[1:])]
    simple, union = hulls(lo, hi, gaps)
    worlds = dict(box=simple, holes=union)
    if strong:
        l, h = corners(scan(*radiance, cap_m=5), z)
        worlds["shift"] = coupled(union, l-4, h+4)
        if details is not None:
            details.update(low=l-4, high=h+4, radiance=radiance)
    return worlds, gaps


def measures(v, z, r, key, cert):
    sign, x, y = key
    for a, t in ((v, r), (diff(v), diff(r))):
        check((np.minimum(t, 0) <= a) & (a <= np.maximum(t, 0)), "one-fold protection")
    pred = z+v
    check(max(abs(pred)) <= 4*T and max(abs(pred[V]-pred[U])) <= T//4, "output")
    ring = np.isin(np.maximum(abs(X-x), abs(Y-y)), [13, 14])
    inner = disc(x, y)
    check(len(inner) == 13 and ring.sum() == 216 and not v[ring].any() and not r[ring].any(),
          "center rings")
    check(z[ring].sum()*13 == z[inner].sum()*216, "initial plane")
    num, den = int(v[inner].sum()), int(r[inner].sum())
    recovery = F(num, den)
    check(den*sign > 0 and 0 <= cert <= recovery <= 1, "recovery")
    moved = np.count_nonzero(v)
    dh = F(int(abs(v).sum()), T*P)
    dc = F(int(abs(diff(v)).sum()), T*198)
    e = v-r
    sym = lambda x: diff(x).reshape(-1, 2).sum(axis=1)
    parts = dict(height=int(dh >= F(1, 50)), motion=int(moved >= 55), contrast=int(dc >= F(1, 100)),
                 recovered=int(recovery >= Q))
    actual, certified = int(all(parts.values())), int(cert >= Q)
    return dict(**parts, actual=actual, certified=certified, joint=actual*certified, moved=moved,
                recovery_num=recovery.numerator, recovery_den=recovery.denominator,
                cert_num=cert.numerator, cert_den=cert.denominator, height_gain_m=float(dh),
                contrast_gain_m=float(dc), mae_m=int(abs(e).sum())/(T*P),
                contrast_mae_m=int(abs(diff(e)).sum())/(T*198),
                sym_mae_m=int(abs(sym(e)).sum())/(T*198), sym_worse=int((abs(sym(e)) > abs(sym(r))).sum()),
                truth_m=den/(13*T), center_m=num/(13*T), center_error_m=abs(den-num)/(13*T),
                contrast_worse=0, height_worse=0)


def examine(scene, record, full=True):
    z = ticks(scene["initial_m"])
    worlds, gaps = infer(scene["codes"], z, full)
    actions = {k: movement(z, branches) for k, branches in worlds.items()}
    v = actions["box"]
    f, worst_key, w = worst(v, worlds["box"])
    proposal = movement(z, worlds["box"], protect=False)
    # Only scoring and diagnostic columns below use hidden labels.
    r = ticks(scene["truth_m"])-z
    key = (-1 if scene["level"].endswith("pit") else 1, *scene["metadata"]["center_xy"])
    stats = measures(v, z, r, key, f)
    for name,val in stats.items():
        check(str(val) == record[name], f"official {record['case']} {name} {val} vs {record[name]}")
    branches = worlds["box"]
    check(len({b.s for b in branches}) == int(record["signs"]) and
          len({(b.x, b.y) for b in branches}) == int(record["centers"]), "counts")
    reached = w.s*w.c
    proof = measures(v, z, reached, worst_key, f) if full else None
    if full:
        check(F(proof["recovery_num"], proof["recovery_den"]) == f, "attainment")
    out = dict(case=record["case"], group=int(record["group"]), level=record["level"],
               actual=stats["actual"], recovered=stats["recovered"], contrast=stats["contrast"],
               recovery=F(stats["recovery_num"], stats["recovery_den"]), box=f,
               branches=len(branches), holes_n=len(gaps), worst="/".join(map(str, worst_key)),
               truth_key="/".join(map(str, key)), numer=w.s*int(v[w.inner].sum()), denom=w.cap(),
               gap_hits=sum(p < reached[k] < q for k, p, q in gaps),
               terrain_sha256=sha((z+reached).astype("<i2").tobytes()),
               action_sha256=sha(v.astype("<i2").tobytes()),
               no_contrast=worst(proposal, branches)[0],
               no_contrast_unsafe=int(np.any(proposal != v)))
    for name, choices in worlds.items():
        live = [b for b in choices if b.key == key]
        check(live and any(member(b.s*r, b.x, b.y, b.a, b.c) for b in live), "true terrain excluded")
        if name == "box":
            out["known_center"] = worst(v, live)[0]
            continue
        u = actions[name]
        check(np.all(abs(v) <= abs(u)), "step regressed")
        cert = worst(u, choices)[0]
        fixed = worst(v, choices)[0]
        check(cert >= fixed >= f, "certificate regressed")
        extra = measures(u, z, r, key, cert)
        out.update({name+"_fixed": fixed, name: cert, name+"_actual": extra["actual"],
                    name+"_joint": extra["joint"], name+"_branches": len(choices)})
    return out


def dump(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("ascii")


def summarize(rows):
    group_rows = []
    names = ("actual","recovered","contrast","box","known_center","no_contrast","holes_fixed",
             "holes","holes_actual","holes_joint","shift_fixed","shift","shift_actual","shift_joint")
    for g, old in enumerate(read_csv(RES/"trials.csv")):
        local = [r for r in rows if r["group"] == g]
        check(len(local) == 4 and int(old["group"]) == g, "group")
        group = {k:int(all(r[k] >= Q for r in local)) for k in names}
        for new, label in (("actual","actual"),("recovered","recovered"),("contrast","contrast"),
                           ("box","certified")):
            check(group[new] == int(old["soft_"+label]), "official group")
        check(group["actual"]*group["box"] == int(old["soft_joint"]), "joint")
        group_rows.append(dict(group=g, **group))
    check(len(group_rows) == 64, "groups")
    return group_rows


def main():
    parser = ArgumentParser()
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    scenes, records = data()
    t0 = time.monotonic()
    rows = []
    for idx, key in enumerate(scenes, 1):
        strong = key[1] in LEVELS[:4]
        row = examine(scenes[key], records[key], strong)
        if strong:
            rows.append(row)
        if idx % 32 == 0:
            print(idx, round(time.monotonic()-t0,1), flush=True)
    groups = summarize(rows)
    for name, result in (("scenes.csv", rows), ("groups.csv", groups)):
        path = HERE/name
        payload = dump(result)
        if args.save and not path.exists():
            with path.open("xb") as stream:
                stream.write(payload)
        check(path.read_bytes() == payload, "replay mismatch")
        print(name, sha(payload))
    for name in list(groups[0])[1:]:
        print(name, sum(r[name] >= Q for r in rows), sum(r[name] for r in groups))


if __name__ == "__main__":
    main()
