"""E022 offline owner interface. No random seed generation, fallback or prediction."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
from eimmart_sim import release20 as base
from aperture_sim import selection as sel, storage

GROUPS, N, need = sel.GROUPS, sel.N, sel.need
digest, encode, once, plain, read, sha = base.digest, base.encode, base.old.once, base.plain, base.read, base.sha
BASELINE = "c7481767437285639fa09851bf492b2f2875c707"
BASE_SOURCES = "9b2739c79a6db5e6fbeae7f6eb2c0a7ad912a8ed63a2cb6af2dc4faae0fa93f7"
ORIGINAL = {
    "sources.json": "3f0757ee00390ad720545811c8eeba5b536215969759683f93d4ac6dabbd5b4b",
    "camera_sources.json": "5f06f30cf15c960654f9b99f3cba66ebee4a9c43550451a16a7010d2090ae837",
}


def _committed(root, rev, files):
    """Match checkout bytes to the externally fixed revision. Paths come only from code."""
    names = [p.relative_to(root).as_posix() for p in files]
    request = "".join(rev+":"+name+"\n" for name in names).encode()
    blobs = subprocess.check_output(["git", "-C", str(root), "cat-file", "--batch"], input=request)
    sources = {}
    for name, path in zip(names, files, strict=True):
        header, _, rest = blobs.partition(b"\n")
        fields = header.split()
        need(len(fields) == 3 and fields[1] == b"blob", "missing frozen source "+name)
        n = int(fields[2])
        raw, blobs = rest[:n], rest[n+1:]
        need(rest[n:n+1] == b"\n" and raw and read(path).replace(b"\r\n", b"\n") == raw,
             "unfrozen source "+name)
        sources[name] = digest(raw)
    need(not blobs, "unexpected Git output")
    return sources


def _extra(root, rev):
    protocol = root/"06_实验与结果"/"protocols"
    alg = root/"05_算法代码"
    old, new = alg/"eimmart_pair", alg/"aperture_pair"
    files = [HERE/n for n in ("release22.py", "selection.py", "storage.py")]
    files.extend(HERE.parent/n for n in ("next_orbit/gate.py", "reiner_orbit/__init__.py",
                                         "reiner_orbit/support.py", "orbit/pushbroom.py"))
    files.extend(HERE.parent/"eimmart_region"/n for n in
                 ("spots.csv", "edges.csv", "cameras.csv", "audit.json", "exclusion.json"))
    files.extend((protocol/"E022.json", protocol/"E022_实施.md", old/"sources.json",
                  old/"camera_sources.json", new/"sources.json", new/"target.py"))
    sources = _committed(root, rev, files)
    spec = json.loads(read(protocol/"E020.json"))
    need(json.loads(read(protocol/"E022.json")) == dict(spec, id="E022"), "E022 geometry contract")
    for name, pin in ORIGINAL.items():
        need(sources[(old/name).relative_to(root).as_posix()] == pin, "old pair manifest changed")
    upstream = json.loads(read(new/"sources.json")).get("upstream_sha256_lf")
    need(upstream, "missing new pair upstream sources")
    return sources


def commitments(args):
    pins = {g: sha(getattr(args, "seed_"+g+"_sha")) for g in GROUPS}
    need(pins["a"] != pins["b"], "duplicate seed commitments")
    need(sha(args.windows_sha) == base.camera.WINDOWS_SHA, "station commitment")
    return pins


def binding(args, root):
    pins = commitments(args)
    # Release20 checks the full station file identity, 16 camera inputs, the immutable
    # E014/E020 source versions, commit ancestry or the owner-held freeze file.
    prior = base.binding(SimpleNamespace(freeze=args.freeze, freeze_sha=args.freeze_sha,
                           seed_sha=pins["a"], windows_sha=args.windows_sha), root)
    need(prior["source_digest"] == BASE_SOURCES and prior["count"] == N, "E020 source drift")
    sources = _extra(root, "HEAD" if args.freeze else prior["freeze"])
    need(Path(sel.__file__).resolve() == HERE/"selection.py" and
         Path(storage.__file__).resolve() == HERE/"storage.py" and
         Path(base.__file__).resolve() == HERE.parent/"eimmart_sim"/"release20.py", "module locations")
    return dict(trial="E022", base=BASELINE, freeze=prior["freeze"], source_digest=digest(encode(sources)),
                inherited_digest=BASE_SOURCES, windows_sha256=prior["windows_sha256"], seed_sha256=pins,
                group_order=list(GROUPS), per_group=N, count=2*N, allowed_orbits=list(sel.ORBITS))


def _paths(args):
    root, vault, images = map(plain, (args.root, args.private, args.images))
    need(root == HERE.parents[1] and root == Path.cwd().resolve(), "run from the integrated root")
    seeds = {g: plain(getattr(args, "seed_"+g)) for g in GROUPS if getattr(args, "seed_"+g)}
    need(args.action == "verify" or len(seeds) == 2, "both seed paths required")
    paths = [vault, images, *seeds.values()]
    if args.freeze:
        paths.append(plain(args.freeze))
    if args.action == "disclose":
        dst = plain(args.disclose_to)
        paths.extend((plain(args.score_file), dst, plain(dst.with_name(dst.name+".partial"))))
    for i, p in enumerate(paths):
        need(not root.is_relative_to(p) and all(not (p.is_relative_to(q) or q.is_relative_to(p))
                                               for q in paths[:i]), "separate inputs and outputs")
    return root, vault, images, seeds


def _seeds(paths, bind):
    seeds = {g: read(paths[g]) for g in GROUPS}
    sel.seeds_ok(seeds, bind["seed_sha256"])
    return seeds


def _disclose(args, bind, stamp, seeds):
    need(args.confirm_scored is True and stamp == sha(args.manifest_sha), "scoring or manifest")
    sel.seeds_ok(seeds, bind["seed_sha256"])
    raw = read(args.score_file)
    score = digest(raw)
    need(raw and score == sha(args.score_sha) and score not in
         (*bind["seed_sha256"].values(), bind["freeze"], stamp, digest(encode(bind)),
          bind["source_digest"], bind["inherited_digest"], bind["windows_sha256"]), "score identity")
    once(args.disclose_to, encode(dict(**bind, manifest_sha256=stamp, score_sha256=score,
                                      seed_hex={g: seeds[g].hex() for g in GROUPS})))


def owner(args):
    need(args.action in ("generate", "verify", "disclose"), "invalid operation")
    if args.action == "generate":
        need(args.confirm_release is True, "explicit owner release")
    if args.action == "disclose":
        need(args.confirm_scored is True, "attest completion of both groups and arms")
    root, vault, images, paths = _paths(args)
    bind = binding(args, root)
    pool = sel.population()
    sel.feasibility(pool)
    if args.action == "generate":
        seeds = _seeds(paths, bind)
        storage.reserve(vault, images, bind)
        cases = sel._select(seeds, bind["seed_sha256"], pool)
        from eimmart_sim import simulate as sim
        need(Path(sim.__file__).resolve() == HERE.parent/"eimmart_sim"/"simulate.py", "simulation")

        def render(cams, case):
            sim.native(sim.runtime(), cams)
            return base.old.render_native(cams, case, sim)

        stamp = storage.batch(vault, images, bind, cases, sim.pair, render)
    else:
        stamp = storage.batch(vault, images, bind)
        if args.manifest_sha is not None:
            need(stamp == sha(args.manifest_sha), "external manifest mismatch")
        if args.action == "disclose":
            _disclose(args, bind, stamp, _seeds(paths, bind))
    print(args.action, "verified", 2*N, "manifest_sha256", stamp)


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    subs = p.add_subparsers(dest="action", required=True)
    subs.add_parser("self-test")
    subs.add_parser("census")
    for cmd in ("preflight", "generate", "verify", "disclose"):
        q = subs.add_parser(cmd, allow_abbrev=False)
        q.add_argument("--root", type=Path, required=True)
        for g in GROUPS:
            q.add_argument("--seed-"+g+"-sha", "--seed-sha-"+g, required=True)
        q.add_argument("--windows-sha", required=True)
        q.add_argument("--freeze-sha", required=True)
        q.add_argument("--freeze", type=Path)
        if cmd == "preflight":
            continue
        for name in ("images", "private"):
            q.add_argument("--"+name, type=Path, required=True)
        for g in GROUPS:
            q.add_argument("--seed-"+g, type=Path, required=cmd != "verify")
        if cmd == "generate":
            q.add_argument("--confirm-release", action="store_true", required=True)
        else:
            q.add_argument("--manifest-sha", required=cmd == "disclose")
        if cmd == "disclose":
            q.add_argument("--confirm-scored", action="store_true", required=True)
            q.add_argument("--score-file", type=Path, required=True)
            q.add_argument("--score-sha", required=True)
            q.add_argument("--disclose-to", type=Path, required=True)
    return p


def main():
    args = parser().parse_args()
    if args.action == "self-test":
        import unittest
        from aperture_sim import test_release22
        suite = unittest.defaultTestLoader.loadTestsFromModule(test_release22)
        if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
            raise SystemExit(1)
    elif args.action == "census":
        print(json.dumps(sel.feasibility(sel.population()), sort_keys=True))
    elif args.action == "preflight":
        root = plain(args.root)
        need(root == HERE.parents[1] and root == Path.cwd().resolve(), "run from the integrated root")
        bind = binding(args, root)
        print(json.dumps(dict(binding_sha256=digest(encode(bind)), binding=bind,
                              census=sel.feasibility(sel.population())), sort_keys=True))
    else:
        owner(args)


if __name__ == "__main__":
    main()
