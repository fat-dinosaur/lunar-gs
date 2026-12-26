"""Owner-only E020 synthetic release. No default seed, window file, or authorization."""
import argparse
import csv
import io
import json
from pathlib import Path
import re
import subprocess
import sys
from copy import deepcopy

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
from next_sim import release14 as old
from eimmart_sim import recipes, camera
from eimmart_sim.recipes import local, CFG, PLAN, CENTERS
from eimmart_sim.windows import coverage

need, digest, read, plain, encode = old.need, old.digest, old.read, old.plain, old.encode
COUNT = old.COUNT
paths = local(old.paths, HERE=HERE)
ORBIT = HERE.parent/"eimmart_orbit"
WINDOWS = ORBIT/"station_windows.csv"


def sha(s):
    need(isinstance(s, str) and re.fullmatch("[0-9a-fA-F]{64}", s), "SHA-256 required")
    return s.lower()


def station_table(data, windows_sha):
    """The digest is supplied by the owner after the geometry freeze, never self-selected."""
    need(digest(data) == sha(windows_sha), "window SHA mismatch")
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    need(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames)
         and {"site", "orbit", "lon_e_deg", "lat_n_deg", "stable_64", "interpolated",
              "windows_64_m"} <= set(reader.fieldnames), "station schema")
    population = recipes.candidates()
    rows = list(reader)
    need(len(rows) == len(population) == 364, "364 station windows required")
    spans = {}
    for (key, q), r in zip(population.items(), rows, strict=True):
        need(None not in r and (r["site"], int(r["orbit"]), float(r["lon_e_deg"]), float(r["lat_n_deg"]))
             == (key, q["orbit"], q["lon"], q["lat"]), "window identity or order")
        need(r["stable_64"] == "1" and r["interpolated"] == "checked", "unchecked support")
        spans[key] = json.loads(r["windows_64_m"])
    coverage(spans)
    return spans


def binding(args, root):
    """Freeze using E014's commit or externally pinned freeze-file modes."""
    def git(*argv):
        return subprocess.check_output(["git", "-C", str(root), *argv]).strip().decode("utf8")
    need(Path(git("rev-parse", "--show-toplevel")).resolve() == root, "checkout")
    freeze = args.freeze_sha.lower()
    if args.freeze:
        data = read(args.freeze)
        need(data and digest(data) == sha(freeze), "wrong freeze file")
        rev = "HEAD"
    else:
        need(re.fullmatch("[a-f0-9]{40}", freeze) and git("rev-parse", freeze+"^{commit}") == freeze,
             "full immutable commit required")
        git("merge-base", "--is-ancestor", freeze, "HEAD")
        rev = freeze
    prior = HERE.parent/"next_sim"
    reused = [prior/n for n in ("recipes.py", "plan.json", "physics.py", "windows.py", "checks.py",
                                "simulate.py", "handoff.py", "release14.py")]
    checked = [HERE/n for n in ("recipes.py", "simulate.py", "handoff.py", "windows.py",
                                "plan.json", "PLAN.md", "release20.py", "camera.py")]
    checked.extend([*reused, CENTERS, WINDOWS, ORBIT/"runtime.py",
                    root/"06_实验与结果"/"protocols"/"E020.json"])
    # E020 contract.py delegates to the pinned E014 constructor. No camera index or lock files.
    need(sha(args.windows_sha) == camera.WINDOWS_SHA, "unexpected E020 station table")
    camera.selected(read(ORBIT/"inputs.csv"))
    checked.extend(ORBIT/name for name in ("contract.py", "inputs.csv", "support.py"))
    checked.extend(HERE.parent/"next_orbit"/name for name in
                   ("runtime.py", "reference.py", "inputs.py", "plan.json"))
    checked.append(HERE.parent/"reiner_orbit"/"runtime.py")
    sources = {}
    for path in dict.fromkeys(checked):
        rel = path.relative_to(root).as_posix()
        data = read(path)
        oid = git("rev-parse", rev+":"+rel)
        need(oid == git("hash-object", "--", rel), "unfrozen source "+rel)
        if path in reused or path == CENTERS:
            source = PLAN["source"] if path in reused else PLAN["centers_commit"]
            need(oid == git("rev-parse", source+":"+rel), "changed reference "+rel)
        sources[rel] = digest(data.replace(b"\r\n", b"\n"))
    need(Path(old.__file__).resolve() == prior/"release14.py"
         and Path(recipes.__file__).resolve() == HERE/"recipes.py"
         and Path(recipes.prior.__file__).resolve() == prior/"recipes.py", "module locations")
    return dict(trial="E020", base=PLAN["source"], freeze=freeze, windows_sha256=sha(args.windows_sha),
                seed_sha256=sha(args.seed_sha), source_digest=digest(encode(sources)), count=COUNT)


def validate_selection(cases, pool, development, edges):
    sites = [c["site"] for c in cases]
    need(len(sites) == len(set(sites)) == COUNT and set(sites) <= set(pool), "invalid sites")
    need(len({pool[development]["orbit"]} | {pool[k]["orbit"] for k in sites}) == COUNT+1,
         "orbit reuse")
    need(all(sum(a <= pool[s]["lat"] < b for s in sites) == 1
             for a, b in zip(edges, edges[1:])), "one site per band")


def _select(seed, bind, spans):
    """Entered only after owner confirmation, frozen inputs and runtime validation."""
    def permit():
        need(len(seed) == 32 and digest(seed) == bind["seed_sha256"], "seed mismatch")
        need(CFG["held_count"] == COUNT and len(spans) == CFG["stations"]["n"], "census mismatch")
    permit()
    cfg = deepcopy(CFG)
    cfg["seed_sha256"] = bind["seed_sha256"]
    draw = local(recipes.prior.draw, require_release=permit, CFG=cfg, eligible=recipes.eligible,
                 population=local(recipes.prior.population, CFG=cfg))
    cases = draw(seed, cfg["development"], spans)
    validate_selection(cases, recipes.eligible(spans), cfg["development"]["site"],
                       cfg["stations"]["latitude_edges_deg"])
    return cases


def owner(args):
    root, vault, images, seed_path = paths(args)
    bind = binding(args, root)
    spans = station_table(read(WINDOWS), bind["windows_sha256"])
    lock = vault/"binding.json"
    if lock.exists():
        previous = json.loads(read(lock))
        need(all(previous.get(k) == v for k, v in bind.items()), "existing release changed")
    if args.action == "generate":
        need(args.confirm_release, "explicit independent owner authorization")
        from eimmart_sim import simulate as sim
        rt = sim.runtime()
        need(Path(sim.__file__).resolve() == HERE/"simulate.py", "wrong simulation")
        cases = _select(read(seed_path), bind, spans)
        bind["recipes_sha256"] = recipes.signature(cases)

        def render(cams, case):
            sim.native(rt, cams)
            return old.render_native(cams, case, sim)
        stamp = old.batch(vault, images, bind, cases, sim.pair, render)
    else:
        need(args.action in ("verify", "disclose") and lock.is_file(), "no prior release")
        bind["recipes_sha256"] = sha(previous["recipes_sha256"])
        stamp = old.batch(vault, images, bind)
        if args.action == "disclose":
            need(args.confirm_scored, "explicit scoring attestation")
            old.disclose(args, vault, images, bind, read(seed_path))
    print(args.action, "verified", COUNT, "manifest_sha256", stamp)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="action", required=True)
    subs.add_parser("self-test")
    for cmd in ("generate", "verify", "disclose"):
        q = subs.add_parser(cmd)
        for name in ("root", "images", "private"):
            q.add_argument("--"+name, type=Path, required=True)
        q.add_argument("--seed", "--seed-path", type=Path, required=True)
        q.add_argument("--seed-sha", "--seed-sha256", required=True)
        q.add_argument("--windows-sha", "--windows-sha256", "--window-sha", required=True)
        q.add_argument("--freeze-sha", required=True)
        q.add_argument("--freeze", type=Path)
        if cmd == "generate":
            q.add_argument("--confirm-release", action="store_true", required=True)
        if cmd == "disclose":
            q.add_argument("--manifest-sha", required=True)
            q.add_argument("--score-file", type=Path, required=True)
            q.add_argument("--score-sha", required=True)
            q.add_argument("--confirm-scored", action="store_true", required=True)
            q.add_argument("--disclose-to", type=Path, required=True)
    args = p.parse_args()
    if args.action == "self-test":
        import unittest
        from eimmart_sim import test_adapter, test_gate
        suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(module)
                                   for module in (test_adapter, test_gate))
        result = unittest.TextTestRunner().run(suite)
        if not result.wasSuccessful():
            raise SystemExit(1)
    else:
        owner(args)


if __name__ == "__main__":
    main()
