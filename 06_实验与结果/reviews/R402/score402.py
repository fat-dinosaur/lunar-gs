"""Sealed R402 comparison. The offline reference can be opened only after both prechecks."""
from pathlib import Path
import csv
import hashlib
import io
import sys
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from lock402 import (np, HERE, B, SHAPE, CROP, FB, DELTA, ROLES, GATES, require, load, save, read,
                     sha, lf, job, plain, memory)
from audit402 import views
from single391 import parse
from judge391 import summary, transition, masks

LOCKS = ("PLAN.md", "lock402.py", "audit402.py", "score402.py", "checks402.py", "verify402.py",
         "seal.json", "reload.json", "independent/pre.json", "independent/cross.py")
RELEASE = HERE/"release.json"
KEYS = ("classic", "group", "classic.main", "group.main")


def prepare(root, status, replay=False):
    seal, full, base, sets, raw = views(root, status, replay)
    require(seal == read(HERE/"seal.json"), "frozen predictions")
    official = read(HERE/"reload.json")
    require(all(v[k] == official[r][k] for r, v in full.items() for k in v), "reload")
    if replay:
        require(full == official, "all views")
    independent = read(HERE/"independent/pre.json")
    require(independent["script"] == lf(HERE/"independent/cross.py"), "alternate precheck")
    z = {}
    for method, plane in sets["half"].items():
        z[method] = plane
        if "." in method:
            z[method+"_loose"] = sets["native"][method]
    require(len(z) == len(independent["predictions_mm"]) == 37, "methods")
    for name, a in z.items():
        k = name if "." in name else name+".direct"
        use = np.isfinite(a)
        sig = hashlib.sha256(use.tobytes()+a[use].astype("<f8").tobytes()).hexdigest()
        require(independent["predictions_mm"][k] == {"answers": int(use.sum()), "sha256": sig},
                "pre-reference cross-check "+k)
    points, edges = masks(base)
    points.update({k: base[k] for k in ("accept", "fallback", "change")})
    # Frozen modifications on the direct export. No localization by outcome.
    for k in ("open", "plane", "photo", "no_anchor"):
        points[k+"_delta"] = ~base["old"] & (abs(raw["group"]-raw[k]) > .5)
    o = base["old"]
    a, b = o[:-1], o[1:]
    vertical = dict(all=np.ones_like(a), OO=a & b, HH=~(a | b), mix=a ^ b, contrast=base["vertical"])
    return z, raw, (points, edges, vertical)


def open_reference(root, old):
    receipt = read(B/"receipt.json")
    f = plain(root/"R391")/"disp0.pfm"
    require(plain(f).stat().st_size == receipt["bytes"] and sha(f) == receipt["sha256"], "receipt")
    d, header = parse(f.read_bytes())
    known = np.isfinite(d)
    require(receipt == header and d.shape == SHAPE and int(known.sum()) == 195696
            and int((known & old).sum()) == 50380 and int((known & ~old).sum()) == 145316, "left ROI")
    return d


def pairs():
    steps = [(r, r+".main") for r in ROLES]
    for suffix in ("", ".main"):
        steps += [(r+suffix, "group"+suffix) for r in ROLES if r != "group"]
        steps += [(r+suffix, "classic"+suffix) for r in ("row", "free", "old")]
        steps += [("photo"+suffix, "open"+suffix), ("open"+suffix, "plane"+suffix)]
    for k in ("group", "pin"):
        steps += [(k, k+".small"), (k+".main", k+".small")]
    steps += [("pin.small", "group.small")]
    steps += [(k, "group.main") for k in ("row", "classic", "free")]
    steps += [(k, "classic.main") for k in ("row", "free")]
    steps += [("old", role+".main") for role in ROLES if role != "old"]
    ordered = list(dict.fromkeys(steps))
    loose = lambda x: x+"_loose" if "." in x else x
    alt = [(loose(a), loose(b)) for a, b in ordered if "." in a or "." in b]
    ordered += [(k, loose(k)) for k in [r+".main" for r in ROLES]+["pin.small", "group.small"]]
    return list(dict.fromkeys(ordered+alt))


def joint(predictions, truth, mask, keys=KEYS):
    """Independent Boolean status predicates. 0 absent, 1 answered and failed, 2 passed."""
    ref = mask & np.isfinite(truth)
    code = np.zeros(int(ref.sum()), np.int16)
    for k in keys:
        p = predictions[k][ref]
        state = np.where(~np.isfinite(p), 0, np.where(abs(p-truth[ref]) <= 10, 2, 1))
        code = (code*3+state).astype(np.int16)
    counts = np.bincount(code, minlength=81)
    return {np.base_repr(i, 3).zfill(4): int(n) for i, n in enumerate(counts) if n}


def diff(z, offset):
    if offset == "x4":
        return z[:, 4:]-z[:, :-4]
    if offset == "y1":
        return z[1:]-z[:-1]
    return z


def decide(rows):
    hits = lambda m: rows["points", m, "H"]["ok10"]
    wins = {}
    for target, against in (("group", ["classic", "free", "row"]),
                            ("group.main", ["classic", "free", "row", "classic.main",
                                            "free.main", "row.main"])):
        delta = {k: hits(target)-hits(k) for k in against}
        wins[target] = dict(pass_all=min(delta.values()) > 0, margins=delta)
    protection = []
    if hits("group.main") < hits("group"):
        protection.append("H_pass_loss")
    if rows["points", "group.main", "O"]["old_loss"]:
        protection.append("lost_correct_old")
    for k in ("group", "classic.main"):
        for kind, strata in (("points", ("all", "O", "H")), ("x4", ("all", "OO", "HH", "contrast"))):
            for g in strata:
                if rows[kind, "group.main", g]["cap100"] > rows[kind, k, g]["cap100"]:
                    protection.append(k+"/"+kind+"/"+g)
    return dict(wins=wins, failures=protection,
                pass_complete=all(v["pass_all"] for v in wins.values()) and not protection)


def calculate(d, z, raw, domains):
    truth = FB/(d+DELTA)
    index = {}
    output = {k: [] for k in ("points", "edges", "pairs", "joint")}
    accurate = domains[0]["O"] & (abs(z["old"]-truth) <= 10)
    for kind, groups in zip(("points", "x4", "y1"), domains, strict=True):
        target = diff(truth, kind)
        planes = {k: diff(a, kind) for k, a in z.items()}
        is_point = kind == "points"
        for k, a in planes.items():
            for g, mask in groups.items():
                row = summary(a, target, mask, d if is_point else None, raw.get(k))
                if is_point:
                    prior = accurate & mask
                    row.update(old_ok=int(prior.sum()),
                               old_loss=int((prior & ~(abs(a-target) <= 10)).sum()),
                               old_missing=int((prior & ~np.isfinite(a)).sum()))
                output["points" if is_point else "edges"].append(
                    dict(kind=kind, method=k, group=g, **row))
                index[kind, k, g] = row
        for g, mask in groups.items():
            for gate in GATES:
                names = KEYS if gate == "half" else (*KEYS[:2], "classic.main_loose", "group.main_loose")
                counts = joint(planes, target, mask, names)
                require(sum(counts.values()) == index[kind, "classic", g]["ref"], "quartet")
                for i, name in enumerate(names):
                    require(sum(n for code, n in counts.items() if code[i] == "2")
                            == index[kind, name, g]["ok10"], "quartet marginal")
                output["joint"].extend(dict(kind=kind, group=g, gate=gate, status=code, n=n)
                                       for code, n in counts.items())
        for before, after in pairs():
            for g, mask in groups.items():
                if is_point:
                    if g not in ("all", "O", "H") and not (before in ("group", "group.main")
                                                            or after in ("group", "group.main")):
                        continue
                elif (before.endswith("_loose") or after.endswith("_loose")) and not (
                        before.startswith(("old", "strict")) or after.startswith(("old", "strict"))):
                    continue
                p = transition(planes[before], planes[after], target, mask)
                r, s = index[kind, before, g], index[kind, after, g]
                require(p["net"] == s["ok10"]-r["ok10"] and p["common"]+p["drop"] == r["both"]
                        and p["common"]+p["add"] == s["both"], "transitions")
                output["pairs"].append(dict(kind=kind, before=before, after=after, group=g, **p))
        memory()
    return output, decide(index)


def export(rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


def permission():
    r = read(RELEASE)
    require(r["allow"] is True and r["pins"] == {name: lf(HERE/name) for name in LOCKS},
            "score lock")


def run(root, out, status):
    permission()
    status.update(gate="predictions")
    z, raw, domains = prepare(root, status)
    status.update(gate="receipt")
    d = open_reference(root, domains[0]["O"])
    status.update(gate="score")
    data, decision = calculate(d, z, raw, domains)
    folder = out/"tables"
    folder.mkdir()
    for name, rows in data.items():
        with (folder/(name+".csv")).open("xb") as f:
            f.write(export(rows))
    save(folder/"decision.json", decision)
    print("sealed table sizes", {k: len(v) for k, v in data.items()})


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("score402.py ROOT")
    job(Path(sys.argv[1]), "score", run)
