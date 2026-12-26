"""Independent tally first. Comparison reads only serialized E026 grades, never grader code."""
from collections import Counter, defaultdict
from csv import DictReader, DictWriter
import hashlib
import io
import json
from math import isfinite

from measure import METHODS, NUMERIC, REGIMES, canonical, require, scene
from vote import evaluate, tail


def sha(b):
    return hashlib.sha256(b).hexdigest()


def pretty(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()


def table(rows):
    buf = io.StringIO()
    writer = DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


def emit(path, b, save):
    if save and not path.exists():
        with path.open("xb") as f:
            f.write(b)
    require(path.read_bytes() == b, "evidence differs "+path.name)


def read_csv(raw):
    header = next(iter(raw.decode().splitlines())).split(",")
    require(len(header) == len(set(header)), "duplicate field")
    return list(DictReader(io.StringIO(raw.decode())))


def run(samples, dev):
    """samples yields (anonymous_id, group, t with x/y/zeta/family/regime, original prediction bytes)."""
    rows, weights, extra, batch = [], [], [], []
    grouped = defaultdict(set)
    for i, (idx, g, t, raw) in enumerate(samples):
        label = (g, t["family"])
        y, z = (t[key].astype("<f8", copy=False).tobytes() for key in ("y", "zeta"))
        grouped[label].add((sha(z), sha(t["x"].tobytes())))
        batch.append((idx, sha(y+z), sha(raw)))
        try:
            a, b, c = scene(idx, g, label[1], t["regime"], t["y"], t["x"], raw)
        except Exception as exc:
            raise ValueError(f"{idx} {label} {t['regime']}: {exc}") from exc
        rows.extend(a)
        weights.extend(b)
        extra.extend(c)
        if (i+1) % 96 == 0:
            print("R115", i+1, flush=True)
    require(all(len(s) == 1 for s in grouped.values()), "pairing")
    require([x[0] for x in batch] == [f"{i:04d}" for i in range(len(batch))]
            and [x[1] for x in batch] == sorted({x[1] for x in batch}), "anonymous order")
    groups, summary, support = evaluate(rows, dev)
    sign = summary["sign"]
    p = tail(sign["gained"], sign["discordant"]-sign["gained"])
    endpoint = []
    for m in ("nominal", "stress"):
        for r in REGIMES:
            sub = [x for x in rows if x["regime"] == r and x["method"] == m]
            off = [x for x in extra if x["regime"] == r and x["method"] == m]
            require(len(off) == (0 if r == m else len(sub)), "endpoint status")
            endpoint.append(dict(method=m, regime=r, n=len(sub),
                                 **{k: sum(x[k] for x in sub) for k in ("action", "worse", "useful")},
                                 protected_gap=sum(x["gap"] for x in sub) if r == m else "",
                                 unprotected_excess=sum(x["excess"] for x in off) if r != m else ""))
    active = [x for x in rows if x["method"] == "full" and x["regime"] == "stress" and x["action"]]
    details = dict(sign_fraction=str(p), joint_scenes=sum(s["n_joint"] for s in support),
                   joint_votes=sum(s["n_joint"] >= 2 for s in support),
                   H3_H4_groups=sum(s["same_group"] for s in support),
                   one_family={k: sum(g["full_"+k] and s[k+"_families"] == 1
                                      for s, g in zip(support, groups, strict=True))
                               for k in ("useful", "central", "shape")},
                   active_stress_scenes=len(active), active_stress_groups=len({x["group"] for x in active}),
                   ordered_digest=sha(canonical(batch)))
    joint = dict(scenes=rows, weights=weights, trials=groups, summary=summary)
    details["independent_sha256"] = sha(canonical(joint))
    return joint, details, support, endpoint


def compare(own, grade):
    """All schemas, integer decisions, strings, intervals, lb and weights exact. Bound float deltas."""
    require(set(grade) == {"scenes.csv", "weights.csv", "trials.csv", "summary.json"}, "grade inventory")
    diffs = defaultdict(list)
    counts = Counter()
    bad = []

    def check(key, label, expected, observed, text):
        if label in NUMERIC or label in ("upper", "p") and not text:
            x, y = float(expected), float(observed)
            require(isfinite(x) and isfinite(y), "finite comparison")
            group = key.split("/")[0]
            atol = 1e-12 if key in ("summary/upper", "summary/sign/p") else 1e-9
            diffs[group+"."+("sign_p" if key == "summary/sign/p" else label)].append((x-y, key))
            mismatch = abs(x-y) > atol
        else:
            counts[key.split("/")[0]] += 1
            if text:
                expected = str(expected)
            mismatch = type(expected) is not type(observed) or expected != observed
        if mismatch:
            bad.append(dict(path=key, independent=expected, replay=observed))

    def nested(path, value, ref):
        if isinstance(value, dict):
            require(set(value) == set(ref), path+" keys")
            for label, v in value.items():
                nested(path+"/"+label, v, ref[label])
        else:
            check(path, path.split("/")[-1], value, ref, False)

    for name, ids in (("scenes", ("case", "method")), ("weights", ("case", "method")), ("trials", ("group",))):
        def key(row):
            return "/".join(str(row[i]) for i in ids)
        expected = {key(row): row for row in own[name]}
        require(len(expected) == len(own[name]), name+" independent keys")
        for row in read_csv(grade[name+".csv"]):
            idx = key(row)
            require(idx in expected, "unexpected or duplicate "+name+" "+idx)
            match = expected.pop(idx)
            require(set(match) == set(row), name+" header")
            for label, value in match.items():
                check(name+"/"+idx+"/"+label, label, value, row[label], True)
        require(not expected, "missing "+name)
    nested("summary", own["summary"], json.loads(grade["summary.json"]))

    def bounds(v):
        largest, key = max(v, key=lambda item: abs(item[0]))
        return dict(n=len(v), changed=sum(d != 0 for d, _ in v), lo=min(v)[0], hi=max(v)[0],
                    max_abs=abs(largest), at=key if largest else None)
    return dict(reference_sha256={k: sha(b) for k, b in grade.items()}, exact_checks=dict(counts),
                independent_minus_reference={k: bounds(v) for k, v in diffs.items()}, failures=bad)
