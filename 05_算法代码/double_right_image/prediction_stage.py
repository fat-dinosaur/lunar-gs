"""Create a gated, copy-only E008 job. No acquisition and no individual test file access."""
from argparse import ArgumentParser
import csv
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path, PurePosixPath
import platform

import contract as c

PROTOCOL = "06_实验与结果/protocols/E008.json"
LOCK = "06_实验与结果/protocols/E008_sources.json"
JOB = "local/external/E008/image_run"
CODE = ("PROTOCOL.md", "pins.json", "contract.py", "observables.py", "sensor.py",
        "delivery.py", "prediction_stage.py", "predict_track.py")
PINS = json.loads((c.HERE/"pins.json").read_bytes())
# The first source-only dry run showed the shared geometry helper also loads its plan.
# Keep the originally frozen pins.json intact and bind the sole additional public file.
PINS["sha256_lf"]["04_月球数据/lalt_orbit/plan.json"] = (
    "46ebe720c8394e81142398444d6779bbbf8670d432f215eb0580e896f44cc689")
GATE_FIELDS = {"summary", "summary_sha256", "prediction_sha256"}


def inventory():
    return sorted([*PINS["sha256_lf"], PROTOCOL, *("05_算法代码/double_right_image/"+x for x in CODE)])


def source_list(root):
    output = {}
    for name in inventory():
        raw = c.clean(root/name).read_bytes()
        if name in PINS["sha256_lf"]:
            c.require(c.sha(raw.replace(b"\r\n", b"\n")) == PINS["sha256_lf"][name],
                      "dependency changed "+name)
        output[name] = c.sha(raw)
    return output


def inputs(root):
    """Read only published inventory files, never probe an asset path."""
    files = {}
    with (root/"04_月球数据/lunokhod_orbit/inputs.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["solution"] not in ("both", "grail", "v02"):
                continue
            pool, name = row["pool"], row["file"]
            c.require(pool in ("orbit", "local") and Path(name).name == name, "unexpected kernel")
            directory = "lunokhod_orbit" if pool == "local" else "orbit"
            files[f"local/{directory}/{name}"] = c.pin(row["sha256"])
    info = json.loads((root/"04_月球数据/lunokhod_images/products.json").read_bytes())
    c.require(tuple(x["id"] for x in info) == c.PIDS and len(files) == 17, "asset count")
    for row in info:
        name = row["id"]
        c.require(files[f"local/lunokhod_orbit/{name}.xml"] == row["label_sha256"] and
                  row["bytes"] == 528929736, "unexpected image label")
        files[f"local/lunokhod_images/{name}.IMG"] = c.pin(row["image_sha256"])
    return {**files, **PINS["spiceypy"]}


def environment():
    versions = {}
    for name in ("numpy", "scipy", "torch", "opencv-python", "opencv-python-headless",
                 "opencv-contrib-python", "threadpoolctl"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return dict(system=platform.system(), machine=platform.machine(),
                python=platform.python_version(), packages=versions,
                spiceypy="8.4.0", device="cpu", threads_per_process=1)


def passage(gate, report):
    c.require(set(gate) == GATE_FIELDS and report["schema"] == c.ARTIFICIAL and
              report["split"] == "test" and report["n"] == 5 and
              type(report["qualified"]) is int and 4 <= report["qualified"] <= 5 and
              type(report["dangerous"]) is int and report["dangerous"] == 0 and
              report["proceed"] is True and
              report["prediction_sha256"] == c.pin(gate["prediction_sha256"]),
              "five-case E008 admission failed")
    c.require(set(report["tables_sha256"]) == {k+".csv" for k in
              ("locations", "methods", "edges", "sectors", "bearings")}, "incomplete gate")
    for value in report["tables_sha256"].values():
        c.pin(value)


def admission(root, freeze_digest):
    """No discovery/glob in retention areas. Only one authorized summary may be read."""
    lock = c.checked(root/LOCK, freeze_digest, 8_000_000, canonical=False)
    src = source_list(root)
    c.require(src == lock["prediction"], "wrong source list or protocol")
    gate = lock["gate"]
    name = gate["summary"]
    p = PurePosixPath(name)
    c.require(p.as_posix() == name and not p.is_absolute() and ":" not in name and
              "\\" not in name and ".." not in p.parts and p.name == "summary.json" and
              (p.parts[:2] == ("06_实验与结果", "replication") or p.parts[:1] == ("local",)),
              "expected a relative E008 summary path")
    report = c.checked(root/name, gate["summary_sha256"], 100_000, canonical=False)
    passage(gate, report)
    return src, {k: gate[k] for k in ("summary_sha256", "prediction_sha256")}


def copy_assets(root, job, hashes):
    """Explicit new regular files only. Check bytes during and after copying."""
    for relative, expected in hashes.items():
        target = c.clean(job/relative)
        c.require(target.is_relative_to(job), "destination escaped staging")
        target.parent.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256()
        with c.clean(root/relative).open("rb") as source, target.open("xb") as dest:
            while data := source.read(4*1024*1024):
                h.update(data)
                dest.write(data)
        c.require(h.hexdigest() == expected == c.file_digest(target), "changed asset "+relative)


def stage(freeze_digest):
    root = c.ROOT
    c.require(Path.cwd().resolve() == root, "run from project root")
    src, gate = admission(root, freeze_digest)
    # No raw asset location has been inspected above this line.
    assets = inputs(root)
    job = c.clean(root/JOB)
    job.mkdir(parents=True, exist_ok=False)
    copy_assets(root, job, {**src, **assets})
    record = dict(schema=c.SCHEMA, freeze_sha256=freeze_digest, gate=gate, prediction=src,
                  assets=assets, environment=environment())
    return c.write(job/"job.json", c.encode(record))


def scan(root, allowed, *, complete):
    """Reject extra files, links, and non-whitelisted directories. Outputs checked separately."""
    possible = {a.as_posix() for name in allowed for a in PurePosixPath(name).parents}
    def walk(folder):
        for file in folder.iterdir():
            c.require(not file.is_symlink() and not file.is_junction(), "linked stage object")
            name = file.relative_to(root).as_posix()
            if name == "out" and file.is_dir():
                continue
            if file.is_dir():
                c.require(name in possible, "unregistered staged directory "+name)
                walk(file)
            else:
                c.require(name in allowed and file.stat().st_nlink == 1, "unexpected staged file")
    walk(root)
    if complete:
        for item in allowed:
            c.require((root/item).is_file(), "missing staged file "+item)


def check_stage(job_sha256, *, for_prediction):
    root = c.ROOT
    c.require(Path.cwd().resolve() == root and c.clean(root) == root, "wrong working directory")
    j = c.checked(root/"job.json", job_sha256)
    c.require(j["schema"] == c.SCHEMA and j["prediction"] == source_list(root) and
              j["assets"] == inputs(root) and set(j["gate"]) == GATE_FIELDS-{"summary"},
              "incorrect stage")
    for signature in (j["freeze_sha256"], *j["gate"].values()):
        c.pin(signature)
    scan(root, {"job.json", *j["prediction"], *j["assets"]}, complete=for_prediction)
    if for_prediction:
        c.require(environment() == j["environment"], "runtime environment changed")
        for file, expected in j["assets"].items():
            c.require(c.file_digest(root/file) == expected, "asset changed "+file)
    return j


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("inventory")
    commands.add_parser("stage").add_argument("freeze_sha256")
    options = parser.parse_args()
    if options.action == "inventory":
        print(json.dumps({"prediction": source_list(c.ROOT)}, ensure_ascii=True, sort_keys=True))
    else:
        print(stage(options.freeze_sha256))
