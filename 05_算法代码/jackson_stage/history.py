"""E014 restricted snapshot resolver for next_orbit.reference and next_orbit.gate.

At packaging verify exact Git queries and their real outputs. At prediction serve
these queries only from the already checked, signed copies. Never search for Git
from an isolated job or modify a camera source.
"""
import hashlib
from importlib import import_module
from pathlib import Path
import subprocess
import sys


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def queries(root, pins):
    """The source list, path identities and direct ancestry are signed in the whitelist."""
    index = pins["objects"]
    parent, child = pins["ancestry"]
    table = {}
    for spec, oid in index.items():
        rev, name = spec.split(":", 1)
        raw = (root/name).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == pins["fixed"][name], "wrong history source "+name)
        # Repository blob identity, checked in addition to the byte SHA-256.
        body = b"blob "+str(len(raw)).encode()+b"\0"+raw
        require(hashlib.sha1(body, usedforsecurity=False).hexdigest() == oid, "Git blob identity "+name)
        table["rev-parse", spec] = (oid+"\n").encode("ascii")
        key = "cat-file", "blob", oid
        require(table.setdefault(key, raw) == raw, "conflicting blob")
    require(len(index) == 12 and len(table) == 22, "incomplete named references")
    table["merge-base", "--is-ancestor", parent, child] = b""
    return table


def verify_checkout(root, pins):
    """A failed or missing repository check aborts packaging before any asset is opened."""
    def run(*cmd):
        return subprocess.check_output(["git", "--no-lazy-fetch", "--no-replace-objects", *cmd], cwd=root)

    require(Path(run("rev-parse", "--show-toplevel").decode().strip()).resolve() == root, "checkout root")
    parent, child = pins["ancestry"]
    require(run("rev-list", "--parents", "-n", "1", child).decode().split() == [child, parent],
            "unexpected handoff ancestry")
    for argv, expected in queries(root, pins).items():
        actual = run(*argv)
        if argv[0] == "rev-parse":
            actual = actual.replace(b"\r\n", b"\n")
        require(actual == expected, "committed camera dependency differs")


def install(root, pins):
    """Change only the process-local query transport before the first camera import."""
    data = root/"04_月球数据"
    require("next_orbit.runtime" not in sys.modules and "next_orbit.gate" not in sys.modules
            and "next_orbit.reference" not in sys.modules, "camera imported before isolation")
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
