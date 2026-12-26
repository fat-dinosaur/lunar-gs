"""E022 人工配对封装的公共约束与无标签复核。"""
from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ALG = HERE.parent
PROJECT = ALG.parent
DATA = PROJECT/"04_月球数据"
if not __package__:
    sys.path.insert(0, str(ALG))
sys.dont_write_bytecode = True
for _k in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from eimmart_blind import seals as base
from eimmart_blind.seals import (encode, inventory, read_bytes, regular, require, separate,
                                 sha, write_new)

require(Path(base.__file__).resolve() == ALG/"eimmart_blind/seals.py" and
        base.HERE == ALG/"eimmart_blind" and base.PROJECT == PROJECT, "wrong E020 source")

SCHEMA = "E022.paired.synthetic.1"
ARMS = {"old": "eimmart_pair", "new": "aperture_pair"}
GROUPS = {"test": ("a", "b"), "dev": ("dev",), "legacy": ("legacy",)}
TRACKS = {"test": {1863, 3081, 4124, 4992, 7773, 8296},
          "legacy": {1168, 2038, 6730, 8468, 8991}, "dev": {9686}}
OLD_PY = ("__init__.py", "_frozen.py", "target.py", "bindings.py", "solver.py",
          "diagnostics.py", "sparse.py")
OLD_BLIND = ("predict.py", "score.py", "seals.py", "nominal.py", "gate.py")
OLD_LOCK = "1780f72a012cf83666324fb442d4549b54ec67db2a09dd36979bad1885435449"
NEW_LOCK = "1fec6c726e763ee8cb7d94d931dba5051880c047eb3fd458578230f806f16925"


def keys(split):
    return base.IDS["dev" if split == "dev" else "test"]


def order(split):
    return tuple((g, k) for g in GROUPS[split] for k in keys(split))


def role_paths(root, split, filename):
    require(filename in {"image.npz", "truth.npz"}, "unknown role file")
    root = regular(root)
    if split == "test":
        inventory(root, GROUPS[split])
    return {g: base.role_paths(root/g if split == "test" else root,
                               "dev" if split == "dev" else "test", filename)
            for g in GROUPS[split]}


def protocol_files():
    folder = PROJECT/"06_实验与结果/protocols"
    return {p.relative_to(PROJECT).as_posix(): regular(p).read_bytes()
            for p in (folder/"E022.json", folder/"E022_实施.md")}


def sources():
    """Legacy LF inventory plus both engines, E022 protocol and this package."""
    digests = base.sources()
    old = ALG/ARMS["old"]
    prefix = "05_算法代码/eimmart_pair/"
    required = [prefix+k for k in (*OLD_PY, "sources.json", "camera_sources.json", "INTERFACE.md")]
    required.extend("05_算法代码/eimmart_blind/"+k for k in OLD_BLIND)
    frozen = {k: digests[k] for k in required}
    require(sha(encode(frozen)) == OLD_LOCK, "E020 source drift from c748176")
    upstream = {}
    for name, n in (("sources.json", 23), ("camera_sources.json", 10)):
        pins = json.loads((old/name).read_bytes())["sha256_lf"]
        upstream[name] = pins
        require(len(pins) == n and all(digests[k] == h for k, h in pins.items()),
                "wrong E020 dependency set")
    new = ALG/ARMS["new"]
    files = {new/f for f in ("__init__.py", "bindings.py", "solver.py", "diagnostics.py", "target.py",
                             "sources.json", "camera_sources.json", "INTERFACE.md")}
    required_new = {p.relative_to(PROJECT).as_posix() for p in files}
    files.update(new.glob("*.py"))
    files.update(HERE/f for f in ("predict.py", "seals.py", "seal.py", "score.py", "gate.py",
                                  "INTERFACE.md"))
    protocols = protocol_files()
    spec = json.loads(regular(PROJECT/"06_实验与结果/protocols/E020.json").read_bytes())
    require(json.loads(protocols["06_实验与结果/protocols/E022.json"]) == dict(spec, id="E022"),
            "unexpected change to E020 machine protocol")
    digests.update({k: sha(raw.replace(b"\r\n", b"\n")) for k, raw in protocols.items()})
    alg_lock = json.loads(regular(new/"sources.json").read_bytes())
    cam_lock = json.loads(regular(new/"camera_sources.json").read_bytes())
    old_py = {prefix+k: frozen[prefix+k] for k in OLD_PY}
    require(alg_lock["sha256_lf"] == upstream["sources.json"] | old_py
            and cam_lock["sha256_lf"] == upstream["camera_sources.json"]
            and alg_lock["upstream_sha256_lf"] == {prefix+k: frozen[prefix+k] for k in upstream},
            "aperture dependency drift")
    for p in files:
        k = p.relative_to(PROJECT).as_posix()
        digest = sha(regular(p).read_bytes().replace(b"\r\n", b"\n"))
        require(digests.setdefault(k, digest) == digest, "conflicting source "+k)
    require(sha(encode({k: digests[k] for k in required_new})) == NEW_LOCK,
            "E022 engine drift from c216e5e")
    return digests


def cohort_check(split, group, meta, layout, used):
    """base.binding_valid handles five distinct bands/orbits within a group."""
    require(group in GROUPS[split] and meta["group"] == group and
            int(layout.window.split("-")[0]) in TRACKS[split], "wrong cohort or orbit")
    for item in (layout.window, meta["image_sha256"], tuple(meta["strip_ids"])):
        require(item not in used, "duplicate window or image across groups")
        used.add(item)


def digest_file(path):
    require(path.suffix.lower() in {".sha256", ".txt"}, "expected a digest file")
    raw = read_bytes(path, 66)
    require(re.fullmatch(rb"[a-f0-9]{64}(?:\r?\n)?", raw), "invalid independent commitment")
    return raw[:64].decode("ascii")


def header(split, code, arms):
    return dict(schema=SCHEMA, split=split, n=len(order(split)), methods=list(base.METHODS),
                sources_sha256_lf=code, arms=arms)


def arm_header(split, arm, code, groups):
    return dict(schema=SCHEMA, split=split, arm=arm, engine=ARMS[arm], n=len(order(split)),
                methods=list(base.METHODS), sources_sha256_lf=code, groups=groups)


def group_header(split, arm, group, code, cases):
    return dict(schema=SCHEMA, split=split, arm=arm, engine=ARMS[arm], group=group,
                n=len(keys(split)), methods=list(base.METHODS), sources_sha256_lf=code,
                cases=cases)


def check_header(h, expected):
    require(encode(h) == encode(expected), "wrong role, order, size, engine or source inventory")


def replay_case(folder, case, split, group, key, seen, used, eligible):
    inventory(folder, ("receipt.json", "maps.npz"))
    r = base.checked_json(folder/"receipt.json", case["receipt_sha256"])
    meta, result = r["binding"], r["result"]
    require(set(meta) == {"split", "key", "image_sha256", "pids", "strip_ids", "step_m", "line0",
                          "lon_E", "lat_N", "strip_stats", "group", "sparse_geometry"}
            and len(meta["strip_stats"]) == 2 and all(
                item["finite_fraction"] == 1. for item in meta["strip_stats"]),
            "unexpected image binding fields or incomplete strips")
    signature = sha(encode(meta))
    require(set(r) == {"binding", "signature", "result", "maps_sha256", "arrays", "nominal"}
            and r["signature"] == signature and case == dict(
                key=key, signature=signature, receipt_sha256=case["receipt_sha256"]),
            "case order or binding mismatch")
    layout = base.binding_valid(meta, split, key, seen)
    cohort_check(split, group, meta, layout, used)
    base.geometry_valid(meta, layout, eligible)
    raw = read_bytes(folder/"maps.npz", 16_000_000)
    require(sha(raw) == r["maps_sha256"], "map bytes changed")
    maps = base.unpack(raw, base.MAPS if result["status"] == "ok" else set(), 16_000_000)
    require(base.array_ids(maps) == r["arrays"], "map identities changed")
    base.check_maps(maps, result)
    if result["chosen"] is not None:
        require(encode(result["chosen"]) == encode(result["modes"]["balanced"]["refined"][0]),
                "nonidentical chosen and first peak")
    require(encode(base.nominal(layout, maps)) == encode(r["nominal"]), "nominal replay changed")
    return r, maps, layout


@dataclass
class Arm:
    digest: str
    groups: dict
    cases: dict


def replay_arm(root, split, arm, pin, code, eligible):
    inventory(root, ("prediction.json", *GROUPS[split]))
    h = base.checked_json(root/"prediction.json", pin)
    groups = h["groups"]
    check_header(h, arm_header(split, arm, code, groups))
    require(set(groups) == set(GROUPS[split]), "wrong groups")
    used, checked = set(), {}
    for group in GROUPS[split]:
        folder = root/group
        inventory(folder, ("prediction.json", *keys(split)))
        batch = base.checked_json(folder/"prediction.json", groups[group])
        cases = batch["cases"]
        check_header(batch, group_header(split, arm, group, code, cases))
        seen = set()
        for key, case in zip(keys(split), cases, strict=True):
            checked[group, key] = replay_case(folder/key, case, split, group, key, seen, used, eligible)
    return Arm(pin, groups, checked)


def replay(root, split, code, pins):
    require(set(pins) == set(ARMS), "wrong arms")
    eligible = base.windows()
    arms = {a: replay_arm(root/a, split, a, pins[a], code, eligible) for a in ARMS}
    for case in order(split):
        old, new = (arms[a].cases[case][0] for a in ARMS)
        require(encode(old["binding"]) == encode(new["binding"]), "unpaired input")
    require(sources() == code, "source changed during replay")
    return arms


def verify(root, split, commitment):
    """Verify both arms against the independent outer commitment before any truth access."""
    root, pin = regular(root), regular(commitment)
    separate(root, pin)
    digest = digest_file(pin)
    inventory(root, ("prediction.json", *ARMS))
    h = base.checked_json(root/"prediction.json", digest)
    code = sources()
    check_header(h, header(split, code, h["arms"]))
    return digest, replay(root, split, code, h["arms"])


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("split", choices=GROUPS)
    ap.add_argument("--package", required=True, type=Path)
    ap.add_argument("--commitment", required=True, type=Path)
    args = ap.parse_args()
    digest, arms = verify(args.package, args.split, args.commitment)
    print(json.dumps(dict(prediction_sha256=digest, verified=len(order(args.split)),
                          arms={k: v.digest for k, v in arms.items()})))
