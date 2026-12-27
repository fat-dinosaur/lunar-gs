"""R176. Read only public E034 summaries. Never import the observation pipeline."""
import ast
from hashlib import sha256
import json
from pathlib import Path
from statistics import median, mean

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1]
SOURCE = RESULTS / "replication/E034"
CODE = RESULTS.parent / "04_月球数据"
WIDTHS = (128, 64)
WINDOWS = range(-7, 8)
OFFSETS = range(-48, 49)
CODES = ("I", "R90", "R180", "R270", "M", "R90M", "R180M", "R270M")
INPUT_SHA = "9766445a26a76bc10fb0236bccb80bdfd281de4a4d29784c0d2ee9d14343bf09"
SCORE_SHA = "6cb3d47d73d37316920f328905c037c09a29356dbea1ebef47df793aa9554e24"


def require(ok, note):
    if not ok:
        raise ValueError(note)


def lf(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


def scoring():
    # Load only the registered pure scoring functions. Imports, scanning and I/O
    # from score34.py are intentionally outside this module's execution path.
    path = CODE / "cross_track/score34.py"
    body = lf(path)
    require(sha256(body).hexdigest() == SCORE_SHA, "scoring implementation changed")
    protocol = RESULTS / "protocols/E034_跨窗偏移.md"
    require(sha256(lf(protocol)).hexdigest() ==
            "f16898fbb4033d4dfb489d57d87104edb1477771d25517828b76cf072805af58", "protocol")
    phase = ast.parse(lf(CODE / "phase_transfer/phase33.py"))
    order, = [ast.literal_eval(n.value) for n in phase.body if isinstance(n, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id == "CODES" for t in n.targets)]
    require(order == CODES, "mapping order changed")
    keep = {"enough", "result", "split", "fold", "select"}
    tree = ast.parse(body)
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in keep]
    env = dict(NA="NA", require=require, CODES=CODES, OFFSET=OFFSETS, WINDOWS=WINDOWS, median=median)
    exec(compile(tree, "score34.py", "exec"), env)
    return env


def documents():
    digest = sha256()
    docs = {}
    names = {f"k{k+7:02d}_w{w:03d}.json" for k in WINDOWS for w in WIDTHS}
    for group in ("panels", "support"):
        paths = sorted((SOURCE / group).glob("*.json"))
        require({p.name for p in paths} == names, group)
        for path in paths:
            raw = lf(path)
            digest.update(path.relative_to(SOURCE).as_posix().encode()+b"\0"+sha256(raw).digest())
            doc = json.loads(raw)
            w, k = doc["width"], doc["k"]
            require(path.name == f"k{k+7:02d}_w{w:03d}.json", "mislabelled panel")
            docs[group, w, k] = doc
    require(digest.hexdigest() == INPUT_SHA and len(docs) == 60, "E034 source drift")
    return docs


def best(values):
    """Largest objective, then smallest magnitude, then smallest signed offset."""
    return max(OFFSETS, key=lambda t: (values[t+48], -abs(t), -t))


def gaps(data, k, train):
    return [min(max(data[k][i][0]-data[j][i][1], data[j][i][0]-data[k][i][1])-1
                for j in train) for i in range(2)]


def check_support(support, selected):
    require(set(map(int, support)) == {0, *[c[0] for c in selected]}, "audited offset set")
    for group in support.values():
        require(set(group) == {"7", "6"}, "phase keys")
        for key, mappings in group.items():
            require(len(mappings) == 8, "support mappings")
            expected = dict(n=4*(13-int(key))**2, any_native=0, here_native=0,
                            any_points=0, here_points=0)
            require(all(a == [expected, expected] for a in mappings), "unexpected native reuse")
    return len(support)


def describe(rows):
    change = [r["delta"] for r in rows]
    common = [r["delta"] for r in rows if r["zero_tested"] and r["held_tested"]]
    return dict(mean_zero=mean(r["zero_score"] for r in rows),
                mean_held=mean(r["held_score"] for r in rows),
                mean_change=mean(change), median_change=median(change),
                increase=sum(d > 0 for d in change), decrease=sum(d < 0 for d in change),
                equal=change.count(0), missing_zero=sum(1-r["zero_tested"] for r in rows),
                missing_held=sum(1-r["held_tested"] for r in rows),
                common_n=len(common), common_mean=mean(common),
                common_increase=sum(d > 0 for d in common),
                edge_held=sum(abs(r["held_m"]) == 48 for r in rows),
                edge_local=sum(abs(r["local_m"]) == 48 for r in rows),
                same_choice=sum(r["held_m"] == r["local_m"] for r in rows),
                joint_high_held=sum(r["held_high"] for r in rows),
                witnesses_held=sum(r["held_witness"] for r in rows))


def extract(docs, w, rules):
    panels = {k: docs["panels", w, k] for k in WINDOWS}
    data = {k: {r["t"]: r for r in doc["rows"]} for k, doc in panels.items()}
    require(sum(p["n"] for p in panels.values())*len(OFFSETS) == 18314861, "domain size")
    joint = np.empty((15, 8, 97))
    intervals = {}
    high = []
    for k, doc in panels.items():
        rows = doc["rows"]
        require([r["t"] for r in rows] == list(OFFSETS) and np.allclose(doc["direction"],
                (.0481317694830585, .9988342345826401), atol=1e-14, rtol=0.), "offset axis")
        intervals[k] = [doc["lines"], [min(r["lines"][0] for r in rows),
                                      max(r["lines"][1] for r in rows)]]
        for row in rows:
            a, b, both = row["counts"]
            require(max(0, a+b-doc["n"]) <= both <= min(a, b) <= max(a, b) <= doc["n"]
                    and len(row["peak"]) == 8 and len(bytes.fromhex(row["signature"])) == 32,
                    "invalid counts")
            for m, item in enumerate(row["peak"]):
                out = rules["result"](item)
                j, u, v = item
                require(j and u and v and both and j[2] <= min(u[2], v[2])+1e-12, "joint")
                joint[k+7, m, row["t"]+48] = j[2]
                if out["high"]:
                    high.append(dict(k=k, mapping=CODES[m], offset_m=row["t"], **out))
    choices = rules["select"](data)
    rows, audited = [], 0
    for k in WINDOWS:
        train = [j for j in WINDOWS if abs(j-k) > 1]
        sep = gaps(intervals, k, train)
        require(min(sep) >= 0 and len(train) in (12, 13), "overlap with training lines")
        audited += check_support(docs["support", w, k]["support"], choices[k])
        check = np.median(joint[np.array(train)+7], axis=0)
        for m, code in enumerate(CODES):
            t, objective, ties = choices[k][m]
            require(best(check[m]) == t and abs(objective-check[m, t+48]) < 1e-14
                    and ties == int((check[m] == check[m].max()).sum()), "fold selection")
            local = best(joint[k+7, m])
            item = dict(width_m=w, k=k, north_m=k*256, mapping=code, train_n=len(train),
                        gap_A1=sep[0], gap_A2=sep[1], held_m=t, median_train_J=objective,
                        ties=ties, local_m=local)
            for role, tau in (("zero", 0), ("held", t), ("local", local)):
                peak = data[k][tau]["peak"][m]
                out = rules["result"](peak)
                tests = [phase[3] for phase in peak[1:]]
                s = -1. if None in tests else min(tests)
                require(out["score"] == s and out["tested"] == int(None not in tests), "test score")
                item.update({role+"_"+key: value for key, value in out.items()})
            item["delta"] = item["held_score"]-item["zero_score"]
            rows.append(item)
    by_code = {m: describe([r for r in rows if r["mapping"] == m]) for m in CODES}
    controls = [[r for r in rows if r["k"] == k and r["mapping"] != "I"] for k in WINDOWS]
    # Two different upper envelopes. Neither is the prespecified seven-way comparison.
    best_control = [max(r["held_score"] for r in part)-max(r["zero_score"] for r in part)
                    for part in controls]
    info = dict(mappings=by_code, audited_window_offsets=audited,
                smallest_line_gaps=[min(r[f"gap_A{i}"] for r in rows) for i in (1, 2)],
                top_control_mean_change=max(by_code[m]["mean_change"] for m in CODES[1:]),
                mean_change_of_best_control_per_window=mean(best_control),
                mean_of_best_control_change_per_window=mean(max(r["delta"] for r in part)
                                                            for part in controls),
                max_I_joint=joint[:, 0].max(), all_joint_hits=high)
    require(by_code["I"]["witnesses_held"] == 0 and len(high) == int(w == 64)
            and all(h["mapping"] == "I" and h["k"] == 2 and h["offset_m"] == -6 and h["witness"]
                    for h in high), "threshold counterexample changed")
    return rows, info, joint[:, 0]


def read():
    docs = documents()
    rules = scoring()
    return {w: extract(docs, w, rules) for w in WIDTHS}
