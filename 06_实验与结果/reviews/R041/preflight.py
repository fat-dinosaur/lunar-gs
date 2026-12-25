"""门禁前静态复核。只读指定提交的公开源码、协议、几何及声明。禁止加载作业和任何门禁样本。"""
import ast
import csv
import io
import json
from pathlib import PurePosixPath
import subprocess

from identity import HERE, METHODS, DOMAINS, VIEWS, SCHEMA, check, decode, encode, pin, sha

REV = "ced870d7fcb35bace8de3da5138132cd95c2e005"
EARLIER = "97af32ff314209fa6db07925599bb707e5bb5c03"
ALGORITHM = "05_算法代码/"
STAGE, IMAGE, PAIR, BLIND = (ALGORITHM+"jackson_"+s+"/" for s in ("stage", "image", "pair", "blind"))
DATA = "04_月球数据/"
PROTOCOL = "06_实验与结果/protocols/E014.json"
OLD = "06_实验与结果/reviews/R041/pins.json"
WHITE_SHA = "e3efe959ae53f45a5d2614fe750b66dc0050939995aa866896b630c846b422ac"
SOURCE_NAMES = ("INTERFACE.md", "history.py", "prediction_stage.py", "sensor.py", "whitelist.json")
EXTRA = [IMAGE+"SCHEMA.md", IMAGE+"verify_public.py", BLIND+"gate.py", BLIND+"seals.py", BLIND+"score.py"]
GATE_SCHEMA = "E014.JACKSONPK01.double-right.synthetic.1"


def git(*args, data=None):
    return subprocess.check_output(["git", "--no-lazy-fetch", "--no-replace-objects", *args],
                                   cwd=HERE.parents[2], input=data)


def blobs(specs):
    result = {}
    ids = {}
    payload = "".join(f"{rev}:{name}\n" for rev, name in specs).encode()
    stream = io.BytesIO(git("cat-file", "--batch", data=payload))
    for key in specs:
        oid, kind, length = stream.readline().split()
        check(kind == b"blob", "not an ordinary source")
        value = stream.read(int(length))
        check(stream.read(1) == b"\n", "broken source stream")
        result[key], ids[key] = value, oid.decode()
    check(not stream.read(1), "unconsumed source")
    return result, ids


def literal(raw, key):
    node, = [n.value for n in ast.parse(raw).body if isinstance(n, ast.Assign)
             and getattr(n.targets[0], "id", None) == key]
    return ast.literal_eval(node)


def assets(files, inputs):
    # These names are dictionary keys. Never resolve any such path on disk.
    runtime = {k: pin(h) for k, h in inputs.items() if k.startswith("local/pkg/Lib/site-packages/spiceypy/")}
    orbit = {}
    for row in csv.DictReader(io.StringIO(files[DATA+"next_orbit/inputs.csv"].decode("utf-8-sig"))):
        if row["solution"] in ("grail", "both", "v02"):
            basename = row["file"]
            key = "local/next_orbit/"+basename
            check("/" not in basename and int(row["bytes"]) > 0 and key not in orbit, "orbit declaration")
            orbit[key] = pin(row["sha256"])
    products = json.loads(files[DATA+"next_images/products.json"])
    images = {}
    for pid, track, item in zip(VIEWS, (16254, 16256), products, strict=True):
        check((item["id"], item["orbit"], item["frame"], item["version"]) ==
              (pid, track, "RIGHT", "v1.9") and item["samples"] == item["header_bytes"] == 5064 and
              item["lines"] == 52224 and item["bytes"] == 5064*(2*52224+1), "image declaration")
        for suffix, label in ((".lbl", "header_sha256"), (".xml", "label_sha256")):
            check(orbit["local/next_orbit/"+pid+suffix] == item[label], "label declaration")
        images["local/next_images/"+pid+".IMG"] = pin(item["image_sha256"])
    check((len(images), len(orbit), len(runtime)) == (2, 16, 10) and
          (runtime | orbit | images) == inputs and len(set(map(str.casefold, inputs))) == 28,
          "declared assets")
    return dict(images=2, labels=4, kernels=12, spiceypy=10, total=28, sha256=sha(encode(inputs)))


def snapshot():
    whitelist = STAGE+"whitelist.json"
    raw = git("cat-file", "blob", REV+":"+whitelist)
    check(sha(raw) == WHITE_SHA, "unexpected whitelist")
    white = decode(raw)
    names = sorted([*white["fixed"], *white["at_freeze"], PROTOCOL, *(STAGE+n for n in SOURCE_NAMES)])
    check(len(white["fixed"]) == 66 and not white["at_freeze"] and len(names) == 72 and
          len(set(map(str.casefold, names))) == 72 and
          all((p.startswith((DATA, ALGORITHM)) or p == PROTOCOL) and ".." not in PurePosixPath(p).parts
              for p in names), "source allowlist")
    hist = [tuple(k.split(":", 1)) for k in white["objects"]]
    check(len(hist) == 12 and all(n in white["fixed"] for _, n in hist), "history paths")
    raw, ids = blobs([(REV, p) for p in names+EXTRA]+hist+[(EARLIER, OLD)])
    files = {k: raw[REV, k] for k in names+EXTRA}
    src = {k: sha(files[k]) for k in names}
    check(all(src[k] == h for k, h in white["fixed"].items()), "fixed SHA mismatch")
    stage = files[STAGE+"prediction_stage.py"]
    check(literal(stage, "NAMES") == SOURCE_NAMES and literal(stage, "PROTOCOL") == PROTOCOL
          and literal(stage, "CODE") == STAGE and literal(stage, "PINS_SHA") == WHITE_SHA and
          literal(stage, "GATE_FIELDS") == {"summary", "summary_sha256", "prediction_sha256"},
          "stage constants")
    check(literal(stage, "ARTIFICIAL") == literal(files[BLIND+"seals.py"], "SCHEMA") == GATE_SCHEMA,
          "gate schema mismatch")
    contract = files[IMAGE+"contract.py"]
    check(literal(stage, "SCHEMA") == literal(contract, "SCHEMA") == SCHEMA and
          list(literal(contract, "METHODS")) == METHODS and list(literal(contract, "MASKS")) == DOMAINS
          and list(literal(stage, "PIDS")) == list(literal(contract, "PIDS")) == VIEWS, "image schema")
    protocol = json.loads(files[PROTOCOL])
    check(protocol["methods"] == METHODS and protocol["roles"]["evaluation"][:2] == VIEWS and
          protocol["axes"] == ["south", "east"] and protocol["grid"] == [129, 129] and
          protocol["pressure_radius_m"] == [3, 6] and protocol["required_orbits"] == 16 and
          protocol["nominal_disk_m"] == 5 and protocol["step_m"] == 1.5 and
          (protocol["sites"], protocol["frames"], protocol["beams"], protocol["same"], protocol["cross"])
          == (436, 1015, 3148, 4202, 6547), "public protocol")
    for rev, p in hist:
        check(raw[rev, p] == files[p] and ids[rev, p] == white["objects"][rev+":"+p], "history pin")
    parent, child = white["ancestry"]
    check(git("rev-list", "--parents", "-n", "1", child).decode().split() == [child, parent],
          "ancestry mismatch")
    for manifest, total in (("sources.json", 19), ("camera_sources.json", 9)):
        deps = json.loads(files[PAIR+manifest])["sha256_lf"]
        check(len(deps) == total and all(src[k] == h for k, h in deps.items()), "solver source mismatch")
    prior = json.loads(raw[EARLIER, OLD])
    was = prior["core"] | prior["files"]
    check(was[IMAGE+"SCHEMA.md"] == sha(files[IMAGE+"SCHEMA.md"]), "changed interface notes")
    changed = {k: dict(before=h, now=src[k]) for k, h in was.items() if k in src and h != src[k]}
    check(set(changed) == {PAIR+"solver.py", IMAGE+"predict_track.py"} and
          was.keys()-src.keys() == {IMAGE+"SCHEMA.md"}, "unexpected migration")
    pins = dict(image=REV, files=src, inputs=white["inputs"])
    audit = dict(revision=REV, previous=EARLIER, previous_pins_sha256=sha(raw[EARLIER, OLD]),
                 fixed=66, at_freeze=0, stage=5, protocol=1, total=len(src),
                 prediction_sources_sha256=sha(encode(src)), pins_sha256=sha(encode(pins)),
                 unchanged=len(was)-len(changed)-1, changed=changed,
                 added=sorted(src.keys()-was.keys()), documentation_only=IMAGE+"SCHEMA.md",
                 assets=assets(files, white["inputs"]), solver=19, camera=9, historical_refs=len(hist),
                 supplemental_public_sources={k: sha(files[k]) for k in EXTRA},
                 schema=SCHEMA, gate_schema=GATE_SCHEMA, synthetic_only=True,
                 stage_or_gate_executed=False, private_assets_read=False, official_review=False)
    return pins, audit


if __name__ == "__main__":
    pins, audit = snapshot()
    for k, value in (("pins.json", pins), ("preflight.json", audit)):
        check((HERE/k).read_bytes() == encode(value), "preflight drift "+k)
        print(k, sha(encode(value)))
    print("PUBLIC SOURCES", audit["total"], "DECLARATIONS", audit["assets"]["total"])
