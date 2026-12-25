"""Custodian-only E016 shuffle, one-time storage and complete regeneration."""
import hmac

from paired_relief import LEVELS, generate
from .public import (archive, directory, encode, ids, inventory, pinned, read, require,
                     sha, verify_inputs)


_VERSION = "E016/paired_batch/v1"
_DEV = bytes(range(32))


def _seed(master, dev):
    require(type(master) is bytes and len(master) == 32, "expected 32-byte master")
    require((master == _DEV) == dev, "seed incompatible with mode")


def _paths(private, images, *, new=False):
    p, q = (directory(path, new=new).resolve(strict=not new) for path in (private, images))
    require(not p.is_relative_to(q) and not q.is_relative_to(p), "overlapping directories")
    return p, q


def _order(master, mode, groups):
    prefix = (_VERSION + "/" + mode + "/").encode("ascii")
    ranked = []
    for g in range(groups):
        for level in LEVELS:
            message = prefix + g.to_bytes(8, "big") + b"/" + level.encode("ascii")
            ranked.append((hmac.digest(master, message, "sha256"), g, level))
    require(len({x[0] for x in ranked}) == len(ranked), "duplicate anonymous rank")
    return [(g, level) for _, g, level in sorted(ranked)]


def _materialize(master, dev):
    names = ids(dev)
    _seed(master, dev)
    mode = "dev" if dev else "formal"
    groups = len(names) // 8
    order = _order(master, mode, groups)
    scenes = {}
    for g in range(groups):
        group = generate(master, g)
        require(tuple(s["level"] for s in group) == LEVELS, "wrong scene order")
        for s in group:
            scenes[g, s["level"]] = s

    # Encode and later write in anonymous order. The public tree never has task-order mtimes.
    public, private, mapping, records = {}, {}, {}, {}
    for key, (g, level) in zip(names, order, strict=True):
        s = scenes[g, level]
        filename = key + ".npz"
        public[filename] = archive(codes=s["codes"], initial_m=s["initial_m"])
        private[filename] = archive(truth_m=s["truth_m"])
        mapping[key] = dict(group=g, level=level, metadata=s["metadata"])
        records[key] = dict(**mapping[key], truth_m=s["truth_m"])
    public["manifest.json"] = encode({k: sha(public[k + ".npz"]) for k in names})
    private["seed.bin"] = master
    private["mapping.json"] = encode(mapping)
    private["manifest.json"] = encode(dict(
        version=_VERSION, mode=mode, image_pin=sha(public["manifest.json"]),
        files={k: sha(v) for k, v in private.items()}))
    return private, public, records


def _write_once(path, files):
    # Publish the manifest last. No existing file can be silently replaced.
    for name, data in files.items():
        with (path / name).open("xb") as stream:
            require(stream.write(data) == len(data), "short write")


def _match(path, expected):
    inventory(path, expected)
    for name, data in expected.items():
        require(read(path / name, len(data)) == data, "replay mismatch at " + name)


def create(master, private, images, *, dev, approved):
    ids(dev)
    require(type(approved) is bool, "expected Boolean approved")
    if not dev and not approved:
        raise PermissionError("formal generation requires explicit approved=True")
    _seed(master, dev)
    p, q = _paths(private, images, new=True)
    hidden, public, _ = _materialize(master, dev)
    p.mkdir(mode=0o700, parents=True, exist_ok=False)
    q.mkdir(mode=0o700, parents=True, exist_ok=False)
    _write_once(p, hidden)
    _write_once(q, public)
    pins = sha(hidden["manifest.json"]), sha(public["manifest.json"])
    verify(p, q, *pins, dev=dev)
    return pins


def replay(private, private_pin, *, dev):
    names = ids(dev)
    p = directory(private)
    inventory(p, ["manifest.json", "seed.bin", "mapping.json", *(k + ".npz" for k in names)])
    pinned(p, private_pin)
    hidden, public, records = _materialize(read(p / "seed.bin", 32), dev)
    _match(p, hidden)
    return public, records


def verify(private, images, private_pin, image_pin, *, dev):
    p, q = _paths(private, images)
    verify_inputs(q, image_pin, dev=dev)
    public, _ = replay(p, private_pin, dev=dev)
    require(sha(public["manifest.json"]) == image_pin, "cross-tree pin mismatch")
    _match(q, public)
