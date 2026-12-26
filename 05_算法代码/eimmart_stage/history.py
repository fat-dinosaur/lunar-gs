"""Exact Git handoff and offline query transport for the E020 camera.

Check every declared object against Git before copying. In the new process
serve only the eleven requests used by the locked camera implementation.
"""
import hashlib
from importlib import import_module
from pathlib import Path
import subprocess
import sys

DATA = "04_月球数据/"
REGION = DATA+"eimmart_region/"
SHOW = {REGION+file for file in ("audit.json", "exclusion.json", "centers.csv", "spots.csv",
                                 "cameras.csv", "edges.csv")} | {DATA+"next_orbit/plan.json"}
REFERENCE = {DATA+"lunokhod_orbit/runtime.py", "05_算法代码/wide_stereo/geometry.py"}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def queries(root, pins):
    """Validate file identities for both commits, including preregistration."""
    parent, child = pins["ancestry"]
    index = pins["objects"]
    plan = REGION+"PLAN.md"
    require(len(index) == 13 and index[parent+":"+plan] == index[child+":"+plan], "changed preregistration")
    table = {}
    for spec, oid in index.items():
        rev, name = spec.split(":", 1)
        require(name in pins["fixed"] and len(rev) == len(oid) == 40, "unregistered object")
        raw = (root/name).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == pins["fixed"][name], "wrong history source "+name)
        body = b"blob "+str(len(raw)).encode()+b"\0"+raw
        require(hashlib.sha1(body, usedforsecurity=False).hexdigest() == oid, "Git blob identity "+name)
        if rev == child and name in SHOW:
            table["show", spec] = raw
        elif name in REFERENCE:
            table["rev-parse", spec] = (oid+"\n").encode("ascii")
            table["cat-file", "blob", oid] = raw
    require(len(table) == 11, "incomplete named references")
    return table


def verify_checkout(root, pins):
    """A failed or missing repository check aborts packaging before any asset is opened."""
    def run(*cmd):
        return subprocess.check_output(["git", "--no-lazy-fetch", "--no-replace-objects", *cmd], cwd=root)

    require(Path(run("rev-parse", "--show-toplevel").decode().strip()).resolve() == root, "checkout root")
    parent, child = pins["ancestry"]
    require(run("rev-list", "--parents", "-n", "1", child).decode().split() == [child, parent],
            "unexpected handoff ancestry")
    table = queries(root, pins)
    for spec, oid in pins["objects"].items():
        require(run("rev-parse", spec).decode().strip() == oid, "wrong committed object")
    for argv, expected in table.items():
        if argv[0] != "rev-parse":
            require(run(*argv) == expected, "committed camera dependency differs")


def install(root, pins):
    """Bind next_orbit.reference.git before eimmart_orbit.contract imports the name."""
    data = root/"04_月球数据"
    require(not any(name in sys.modules for name in (
        "eimmart_orbit.runtime", "eimmart_orbit.contract", "next_orbit.runtime",
        "next_orbit.reference", "next_orbit.inputs", "next_orbit.gate")), "camera imported before isolation")
    table = queries(root, pins)

    def snapshot(*args):
        require(args in table, "camera request outside verified snapshot")
        return table[args]

    sys.path.insert(0, str(data))
    try:
        reference = import_module("next_orbit.reference")
    finally:
        del sys.path[0]
    require(Path(reference.__file__).resolve() == data/"next_orbit/reference.py"
            and reference.ROOT == root and reference.pinned.cache_info().currsize == 0,
            "unexpected camera reference binding")
    reference.git = snapshot
    return reference
