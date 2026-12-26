"""Read only disclosed E024 group 28 and the public R090 edit list."""
from hashlib import sha256
import csv
import json
from pathlib import Path
import sys

from transfer import ROOT, need, np, bounds
from separate import separate

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]/"replication"/"E024"
sys.path.insert(0, str(ROOT/"04_月球数据"))
from paired_relief import _components, generate, LEVELS
from paired_relief.sensor import observe


def read(name):
    return json.loads((E/(name+".json")).read_bytes())


def disclosed():
    seed = bytes.fromhex(read("reveal")["seed_hex"])
    need(sha256(seed).hexdigest() == read("commitment")["master_sha256"], "commitment")
    bank = generate(seed, 28)
    p, h, mats, shifts, eps, meta = _components(seed, 28)
    with (E/"receipts/trials.csv").open(encoding="utf8", newline="") as f:
        ids = {r["level"]: r["case"] for r in csv.DictReader(f)
               if r["group"] == "28" and r["method"] == "shift"}
    need(set(ids) == set(LEVELS) and ids["b_hill"] == "0341", "group labels")
    for idx, scene in enumerate(bank):
        name = ids[scene["level"]]
        true = p+h if idx % 2 else p-h
        codes, boxes = observe(true, mats[idx//2], shifts, eps)
        need((scene["codes"] == codes).all() and (scene["truth_m"]*64 == true[:, 8:41]).all(),
             "disclosed forward")
        yield name, scene["level"], codes, true, shifts, boxes
        if name == "0341":
            edits = json.loads((HERE.parent/"R090"/"edits.json").read_bytes())

            def patch(base, key):
                data = base.copy(order="C")
                for first, n, k in edits[key]:
                    data.flat[first:first+n] = k
                return data

            alt = true.copy()
            alt[:, 8:41] = patch(true[:, 8:41], "h64")
            twin, raw = observe(alt, patch(mats[1], "light"), shifts, patch(eps, "noise"))
            need(twin == codes, "R090 same codes")
            yield "0341-alt", "alternate", twin, alt, shifts, raw


def witness():
    name, _, codes, h, shifts, _ = next(w for w in disclosed() if w[0] == "0341")
    lo, hi = bounds(codes)
    return separate(lo[:, 14], hi[:, 14], h[14], shifts)


def verify(name, text):
    need(sys.argv[1:] in ([], ["--record"]), "usage")
    path = HERE/name
    if sys.argv[1:] and not path.exists():
        with path.open("xb") as f:
            f.write(text.encode())
    need(path.read_bytes() == text.encode(), "changed "+name)
