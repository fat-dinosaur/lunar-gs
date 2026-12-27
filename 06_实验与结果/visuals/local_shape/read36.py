"""R183. Rebuild the admitted quantized shapes, never the underlying images."""
import ast
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1]
ROOT = RESULTS.parent
SOURCE = RESULTS / "replication/E036/panels"
PANELS_SHA = "9efdaedd2d125bd2e6d31f2e95f7e07d32d192bd5063233e036cbb929af7e149"
SHAPE_SHA = "2fa27ad42a68dab2941fa47d839912202526042e4c15cec5da309b51d765f97b"
PROTOCOL_SHA = "64b32f69cf09e20f2aef0b5867d9ff7545cfb720b9d454d4a0f0f2fa91be5b78"
CODES = ("I", "R90", "R180", "R270", "M", "R90M", "R180M", "R270M")
MODELS = ("F", "T", "G", "P")
LEVELS = (0, -2, 2, -4, 4)
PHASES = ((-64, -44, -20, 0, 20, 44, 64), (-54, -32, -10, 10, 32, 54))
XY = np.asarray([(x, y) for axis in PHASES for y in axis for x in axis], dtype=float)/64.
WIDTHS = (128, 64)
WINDOWS = range(-7, 8)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def lf(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


def constant(tree, name):
    node, = [node for node in tree.body if isinstance(node, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)]
    return ast.literal_eval(node.value)


def reference():
    """Only pure definitions in the pinned implementation, no scanner imports."""
    protocol = RESULTS / "protocols/E036_局地形状.md"
    body = lf(ROOT / "05_算法代码/local_shape/shape36.py")
    require(sha256(body).hexdigest() == SHAPE_SHA and sha256(lf(protocol)).hexdigest() == PROTOCOL_SHA,
            "E036 definition changed")
    geo = ROOT / "04_月球数据"
    require(constant(ast.parse(lf(geo / "primary_screen/screen.py")), "PHASES") == PHASES
            and constant(ast.parse(lf(geo / "phase_transfer/phase33.py")), "CODES") == CODES,
            "anchor or mapping order")
    tree = ast.parse(body)
    require(constant(tree, "LEVELS") == LEVELS and constant(tree, "MODELS") == MODELS, "shape family")
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name in ("family", "models", "readout")]
    env = dict(lru_cache=lru_cache, np=np, require=require, LEVELS=LEVELS, MODELS=MODELS, ANCHORS=XY)
    exec(compile(tree, "shape36.py", "exec"), env)
    return env


def quantized(kind, a, b, d):
    # Python's scalar round uses ties to even. Use scalar exp to cross-check NumPy.
    from math import exp
    def z(x, y):
        s = x*x+y*y
        f = exp(-2*s) if kind == "G" else max(1-s, 0)**2 if kind == "P" else 0
        return round(8*(a*x+b*y+d*f))
    return [z(x, y) for x, y in XY.tolist()]


def load():
    digest = sha256()
    docs = {}
    for path in sorted(SOURCE.glob("*.json")):
        raw = lf(path)
        digest.update(path.name.encode()+b"\0"+sha256(raw).digest())
        doc = json.loads(raw)
        w, k = doc["width"], doc["k"]
        require(path.name == f"k{k+7:02d}_w{w:03d}.json" and doc["tau"] in (-6, -5)
                and len(doc["profiles"]) == 225, "window ID")
        require(all(c["overlap"] == 0 for c in doc["cameras"])
                and min(doc["unqueried_rows"]) >= 0 and doc["direct"]["max_score_error"] <= 1e-9,
                "archived support / projection check")
        lo, hi = doc["range_m"]
        require(2*(hi-lo)+1 == doc["n"], "label domain")
        for row in doc["profiles"]:
            s7, s6, both = row["counts"]
            require(max(0, s7+s6-doc["n"]) <= both <= min(s7, s6) <= max(s7, s6) <= doc["n"]
                    and len(row["peak"]) == 8 and len(bytes.fromhex(row["signature"])) == 32,
                    "profile metadata")
            for joint, first, second in row["peak"]:
                for p, n, length in ((joint, both, 3), (first, s7, 4), (second, s6, 4)):
                    require(len(p) == length and lo <= p[0] <= hi and p[0]*2 % 1 == 0
                            and 1 <= p[1] <= n and -1 <= p[2] <= 1, "peak domain")
                require(joint[2] <= min(first[2], second[2])+1e-12, "joint peak")
        docs[w, k] = doc
    require(digest.hexdigest() == PANELS_SHA and len(docs) == 30, "panel source drift")
    return docs


def candidate(w, peak, parameters, dz8):
    i, h = peak["index"], peak["label"]
    kind, a, b, d = parameters[i]
    z8 = int(8*h)+dz8[i].astype(int)
    z = z8/8
    require(z[24] == h+d and np.array_equal(XY[24], [0, 0]), "centre anchor")
    return dict(index=i, basis=kind, h=h, a=a, b=b, d=d, slopeE=200*a/w, slopeN=200*b/w,
                fit=peak["score"], check=peak["transfer"], ties=peak["ties"], center=z[24],
                mean=z.mean(), mean7=z[:49].mean(), mean6=z[49:].mean(), z8=z8.tolist())


def compare(first, second):
    dz = (np.array(second["z8"])-np.array(first["z8"]))/8
    diff = dz-dz.mean()
    scores = [a["check"] for a in (first, second)]
    valid = None not in scores
    s = min(scores) if valid else -1.
    peak = max(abs(dz))
    good = min(first["fit"], second["fit"], s) >= .96
    return dict(valid=valid, score=s, correlations_pass=good, witness=bool(good and peak <= 4),
                mean_delta=dz.mean(), center_delta=dz[24], rms=np.sqrt(np.mean(dz**2)),
                max_abs=peak, centered_rms=np.sqrt(np.mean(diff**2)), centered_max=max(abs(diff)))


def summarize(rows, width):
    index = {(r["mapping"], r["k"], r["model"]): r for r in rows if r["width"] == width}
    stats = {}
    for code in CODES:
        for left, right in ("TF", "GT", "PT", "GP"):
            full, common = [], []
            for k in WINDOWS:
                a, b = index[code, k, left], index[code, k, right]
                full.append(a["score"]-b["score"])
                if a["valid"] and b["valid"]:
                    common.append(full[-1])
            stats[code, left+right] = dict(mean=mean(full), n_common=len(common),
                                          paired=mean(common) if common else None,
                                          improved=sum(v > 0 for v in full))
    comparisons = {}
    for name in ("TF", "GT", "PT", "GP"):
        s = stats["I", name]
        rival = max(CODES[1:], key=lambda c: stats[c, name]["mean"])
        top = stats[rival, name]["mean"]
        comparisons[name] = dict(**s, top_control=rival, top_mean=top,
                                 passes=s["mean"] > max(top, 0) and s["paired"] is not None
                                 and s["paired"] > 0 and s["improved"] >= 9)
    return dict(witnesses={m: [k for k in WINDOWS if index["I", k, m]["witness"]] for m in MODELS},
                comparisons=comparisons)


def read():
    ref = reference()
    parameters, dz8 = ref["family"]()
    require(np.array_equal(np.array([quantized(*p) for p in parameters]), dz8), "dictionary quantization")
    models = ref["models"]()
    rows = []
    for (w, k), doc in load().items():
        for m, code in enumerate(CODES):
            profiles = [item["peak"][m] for item in doc["profiles"]]
            for model, ids in models.items():
                chosen = ref["readout"](profiles, ids)
                for j, peak in enumerate(chosen):
                    idx = min(ids, key=lambda i: (-profiles[i][j][2], i))
                    v = profiles[idx][j]
                    require(peak["index"] == idx and peak["label"] == v[0] and peak["score"] == v[2]
                            and (not j or peak["transfer"] == v[3]), "selector mismatch")
                first, second = [candidate(w, q, parameters, dz8) for q in chosen[1:]]
                rows.append(dict(width=w, k=k, tau=doc["tau"], mapping=code, model=model,
                                 joint=chosen[0]["score"], first=first, second=second,
                                 **compare(first, second)))
    actual = [r for r in rows if r["mapping"] == "I"]
    cases = [r for r in actual if r["width"] == 64 and r["model"] == "G" and r["witness"]
             and r["first"]["d"] != r["second"]["d"]]
    require(len(rows) == 960 and len(actual) == 120 and [r["k"] for r in cases] == [4], "case rule")
    return actual, {w: summarize(rows, w) for w in WIDTHS}
