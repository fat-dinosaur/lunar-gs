"""Owner-only E014 final stage. See RELEASE14.md. No automatic release or network IO."""
import argparse
from contextlib import nullcontext
import csv
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import FunctionType

HERE = Path(__file__).resolve().parent
WINDOW_SHA = "572d274a221ff2f6ff9b028bd062bb8047679b978b5f5d250a93e2461e7b708a"
SOURCE = "5fe77df8671fff545f3f299ba72fbd0b4ba082fe"
PINS = {
    "recipes.py": "b43c38f98e22105ca90c520b8e001fda400db36fe49ec312af3c76293627e39a",
    "simulate.py": "288434b5aff76381e9f14e0a4d30dc2e7e4abb8a761e1b0d9158c8af905ddba7",
    "plan.json": "568f1298ec6fff0e52756f3eb0ecae5a5055e5a314b54cca7e8515ccaf1a44cf",
    "physics.py": "8ba6be8f99117f2b1206bd3f6ffcb0dd0756ee46d096bc265eeea54e5156f7f4",
    "handoff.py": "42f833a51f789405abe5c8d0c49890946eb021eda9da6d9edb06b86e72d31546",
}
COUNT = 5


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(blob):
    return sha256(blob).hexdigest()


def encode(obj):
    return (json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))+"\n").encode()


def plain(path):
    """Never follow links into another delivery."""
    path = Path(os.path.abspath(path))
    need(not path.is_symlink() and not path.is_junction() and path.resolve() == path, "redirected path")
    return path


def read(path):
    p = plain(path)
    need(p.is_file() and p.stat().st_nlink == 1, "expected independent regular file")
    return p.read_bytes()


def once(path, data, verify=False):
    """Write once. A process crash before rename may leave an uncommitted sibling."""
    p = plain(path)
    if verify or p.exists():
        need(read(p) == data, "existing file differs: "+p.name)
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = plain(p.with_name(p.name+".partial"))
    if temp.exists():
        # Recover only a prefix of the deterministic artifact. All other collisions fail.
        need(data.startswith(read(temp)), "unexpected partial")
    with temp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    need(not p.exists(), "concurrent writer")
    temp.rename(p)
    need(read(p) == data, "incomplete write")


def station_table(data, recipes):
    need(digest(data) == WINDOW_SHA, "station_windows.csv has changed")
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
    pop = recipes.candidates()
    need(len(rows) == len(pop) == 436, "expected exactly 436 windows")
    spans = {}
    for (site, q), r in zip(pop.items(), rows, strict=True):
        need((r["site"],int(r["orbit"]),float(r["lon_e_deg"]),float(r["lat_n_deg"])) ==
             (site,q["orbit"],q["lon"],q["lat"]), "station identity/order")
        need(r["stable_64"] == "1" and r["interpolated"] == "checked", "incomplete support check")
        spans[site] = json.loads(r["windows_64_m"])
    need(len(recipes.eligible(spans)) == 247, "different eligible population")
    return spans


def paths(args):
    root, vault, images, seed = map(plain, (args.root,args.private,args.images,args.seed))
    need(root == HERE.parents[1] and Path.cwd().resolve() == root, "run at the integrated root")
    need(not (vault.is_relative_to(images) or images.is_relative_to(vault)), "separate image and private roots")
    need(not any(seed.is_relative_to(p) or root.is_relative_to(p) for p in (vault,images)),
         "keep seed, checkout and output folders separate")
    return root,vault,images,seed


def binding(args, root):
    def git(*argv):
        return subprocess.check_output(["git", "-C", str(root), *argv]).strip().decode("utf8")

    need(Path(git("rev-parse","--show-toplevel")).resolve() == root, "checkout root")
    freeze = args.freeze_sha.lower()
    if args.freeze:
        payload = read(args.freeze)
        need(payload and digest(payload) == freeze, "freeze file SHA-256")
        rev = "HEAD"
    else:
        need(re.fullmatch("[0-9a-f]{40}", freeze) and
             git("rev-parse",freeze+"^{commit}") == freeze, "full freeze commit required")
        git("merge-base","--is-ancestor",freeze,"HEAD")
        rev = freeze
    for name,h in PINS.items():
        need(digest(read(HERE/name).replace(b"\r\n", b"\n")) == h, "changed "+name)
    need(args.windows_sha.lower() == WINDOW_SHA, "unregistered window SHA-256")
    camera = HERE.parent/"next_orbit"
    checked = [HERE/"release14.py", *(HERE/n for n in PINS),
               HERE.parent/"next_region/centers.csv", camera/"station_windows.csv",
               camera/"runtime.py"]
    # Tie the actual camera implementation and its local code/config inventory to this run.
    checked.extend(camera/name for name in ("reference.py","direct.py","gate.py","inputs.py",
                                             "plan.json","inputs.csv","lock.json"))
    checked.append(HERE.parent/"reiner_orbit/runtime.py")
    sources = {}
    for p in dict.fromkeys(checked):
        rel = p.relative_to(root).as_posix()
        need(git("rev-parse",rev+":"+rel) == git("hash-object","--",rel), "unfrozen source "+rel)
        sources[rel] = digest(read(p).replace(b"\r\n", b"\n"))
    return dict(base=SOURCE, freeze=freeze, windows_sha256=WINDOW_SHA,
                source_digest=digest(encode(sources)), count=COUNT)


def select(seed, spans, recipes):
    """Grant the frozen sampler permission in one local function namespace only."""
    cfg = recipes.CFG
    def permit():
        need(len(seed) == 32 and digest(seed) == cfg["seed_sha256"], "seed mismatch")
        need(cfg["held_count"] == COUNT and len(spans) == 436, "size")
    permit()
    fn = recipes.draw
    sampler = FunctionType(fn.__code__, dict(fn.__globals__, require_release=permit), fn.__name__)
    cases = sampler(seed, cfg["development"], spans)
    pool = recipes.eligible(spans)
    sites = [c["site"] for c in cases]
    need(len(sites) == len(set(sites)) == COUNT and set(sites) <= set(pool), "held sites")
    dev = pool[cfg["development"]["site"]]
    need(len({dev["orbit"]} | {pool[k]["orbit"] for k in sites}) == COUNT+1, "distinct orbits")
    edges = cfg["stations"]["latitude_edges_deg"]
    need(all(sum(a <= pool[s]["lat"] < b for s in sites) == 1 for a,b in zip(edges,edges[1:])),
         "one per band")
    return cases


def pack(np, fields):
    buffer = io.BytesIO()
    np.savez(buffer, **fields)
    return buffer.getvalue()


def render_native(cams, case, sim):
    """Use the frozen generator primitives directly. Never change the dev-only entry points."""
    np = sim.np
    need(tuple(cams) == sim.PIDS, "camera order")
    surface, albedo = sim.Surface(case), sim.Albedo(case)
    patches, starts, reports = [], [], []
    for j, pid in enumerate(sim.PIDS):
        c = cams[pid]
        need((c.pid,c.pitch,c.bore,c.f,c.k,c.ns,c.nl,c.span) ==
             (pid,-.007,2496.,701.57,1.83e-5,5064,52224,(24,5024)), "Jackson optics")
        image, top, stats = sim.render(cams, surface, albedo, j)
        patches.append(image)
        starts.append(top)
        reports.append(stats)
    payload = dict(if_image=np.stack(patches), pid=np.array(sim.PIDS), line0=np.array(starts,dtype=np.int32),
                   lon_E=np.asarray(surface.lon), lat_N=np.asarray(surface.lat))
    truth = surface.truth()
    z = truth["height_m"]
    need(z.shape == (129,129) and z.dtype == np.float64 and z[64,64] == case["base_m"]
         and truth["spacing_m"] == 1.5, "truth geometry")
    margin = sim.support(cams,surface,starts,truth)
    need(set(payload) == {"if_image","pid","line0","lon_E","lat_N"} and
         payload["if_image"].shape == (2,400,5064) and payload["if_image"].dtype == np.float32
         and np.isnan(payload["if_image"][:,:,:24]).all()
         and np.isnan(payload["if_image"][:,:,5024:]).all(), "image contract")
    return pack(np,payload), pack(np,truth), dict(cameras=reports, line0=starts, min_truth_margin_px=margin)


def receipt(vault, index, job):
    d = vault/str(index)
    raw = read(d/"checks.json")
    meta = json.loads(raw)
    need(encode(meta) == raw, "noncanonical checkpoint")
    expected = dict(index=index, job=job, image_sha256=digest(read(d/"image.npz")),
                    truth_sha256=digest(read(d/"truth.npz")))
    need(all(meta.get(k) == value for k,value in expected.items()), "case checkpoint mismatch")
    need(set(p.name for p in d.iterdir()) == {"image.npz","truth.npz","checks.json"}, "case contents")
    return dict(**expected, checks_sha256=digest(raw))


def public_layout(images, complete):
    allowed = {str(i) for i in range(1,COUNT+1)}
    present = set()
    if images.exists():
        for d in images.iterdir():
            need(plain(d).is_dir() and d.name in allowed, "unrelated image directory")
            present.add(d.name)
            names = {p.name for p in d.iterdir()}
            need(names == {"image.npz"} if complete else names in
                 (set(),{"image.npz"},{"image.npz.partial"}), "image directory contents")
    need(not complete or present == allowed, "incomplete publication")


def batch(vault, images, bind, cases=None, context=None, render=None):
    """Commit one private checkpoint per index. Publish image copies after five receipts."""
    verify = cases is None
    public_layout(images, verify)
    lock = vault/"binding.json"
    if not lock.exists() and not verify:
        need(not vault.exists() or all(p.name == "binding.json.partial" for p in vault.iterdir()),
             "private directory already used")
        need(not images.exists() or not any(images.iterdir()), "image folder already used")
    once(lock, encode(bind), verify)
    job = digest(encode(bind))
    manifest = vault/"manifest.json"
    done = vault/"published.json"
    sealed = manifest.exists() or verify or done.exists()
    missing = [i for i in range(1,COUNT+1) if not (vault/str(i)/"checks.json").exists()]
    need(not (sealed and missing), "missing sealed case")
    records = {i:receipt(vault,i,job) for i in range(1,COUNT+1) if i not in missing}
    if missing:
        need(len(cases) == COUNT, "incomplete prescription")
        with context() as cams:
            for i in missing:
                d = vault/str(i)
                image,truth,report = render(cams,cases[i-1])
                once(d/"image.npz", image)
                once(d/"truth.npz", truth)
                meta = dict(index=i, job=job, image_sha256=digest(image), truth_sha256=digest(truth),
                            diagnostics=report)
                once(d/"checks.json", encode(meta))
                records[i] = receipt(vault,i,job)
    bundle = encode(dict(job=job, cases=[records[i] for i in range(1,COUNT+1)]))
    once(manifest, bundle, sealed)
    stamp = digest(bundle)
    if done.exists() or verify:
        public_layout(images, True)
    for i in range(1,COUNT+1):
        data = read(vault/str(i)/"image.npz")
        need(digest(data) == records[i]["image_sha256"], "stale private image")
        once(images/str(i)/"image.npz", data, done.exists() or verify)
    public_layout(images, True)
    once(done, encode(dict(manifest_sha256=stamp, published=COUNT)), verify)
    return stamp


def disclose(args, vault, images, bind, seed):
    # This verifies byte identity. Only the owner can attest score completion.
    need(len(seed) == 32 and digest(seed) == bind["seed_sha256"], "disclosure seed mismatch")
    need(args.confirm_scored and args.score_file and args.score_sha and args.disclose_to,
         "explicit scored attestation, score file, digest and private output required")
    manifest = batch(vault,images,bind)
    need(manifest == args.manifest_sha, "wrong scored manifest")
    score = plain(args.score_file)
    dst = plain(args.disclose_to)
    need(not score.is_relative_to(images) and not score.is_relative_to(vault) and
         not dst.is_relative_to(images) and not dst.is_relative_to(vault) and
         dst != score and dst != plain(args.seed), "disclosure isolation")
    raw = read(score)
    need(raw and digest(raw) == args.score_sha and
         digest(raw) not in (bind["seed_sha256"],bind["freeze"],manifest), "score identity")
    once(dst,encode(dict(**bind,manifest_sha256=manifest,score_sha256=args.score_sha,seed_hex=seed.hex())))


def owner(args):
    root,vault,images,seed_path = paths(args)
    bind = binding(args,root)
    sys.path.insert(0,str(HERE.parent))
    from next_sim import recipes
    need(Path(recipes.__file__).resolve() == HERE/"recipes.py", "wrong recipes module")
    spans = station_table(read(HERE.parent/"next_orbit/station_windows.csv"),recipes)
    cfg = recipes.CFG
    bind["seed_sha256"] = cfg["seed_sha256"]
    if (vault/"binding.json").exists():
        previous = json.loads(read(vault/"binding.json"))
        need(all(previous.get(k) == v for k,v in bind.items()), "previous authorization differs")
    if args.action == "generate":
        need(args.confirm_release, "owner release is required")
        from next_sim import simulate as sim
        rt = sim.runtime()
        need(Path(rt.__file__).resolve() == HERE.parent/"next_orbit/runtime.py", "wrong camera module")
        need(Path(sim.__file__).resolve() == HERE/"simulate.py", "wrong renderer")
        seed = read(seed_path)
        cases = select(seed,spans,recipes)
        bind["recipes_sha256"] = recipes.signature(cases)
        def render(cams, case):
            need(isinstance(cams, rt.Cameras) and hasattr(cams, "coverage") and
                 (cams.solution,cams.timing,cams.bus,cams.engine) == ("grail","pds3","v02","direct"),
                 "unapproved camera solution")
            return render_native(cams,case,sim)
        stamp = batch(vault,images,bind,cases,rt.pair,render)
    else:
        prior = json.loads(read(vault/"binding.json"))
        bind["recipes_sha256"] = prior["recipes_sha256"]
        stamp = batch(vault,images,bind)
        if args.action == "disclose":
            need(args.confirm_scored, "owner confirmation of finished scoring required")
            seed = read(seed_path)
            need(len(seed) == 32 and digest(seed) == cfg["seed_sha256"], "seed mismatch")
            disclose(args,vault,images,bind,seed)
    print(args.action, "verified", COUNT, "manifest_sha256", stamp)


def self_test():
    """Five byte-string substitutes, an artificial seed and a deliberate outage. No project inputs."""
    from types import SimpleNamespace
    anchor = HERE/"raw"
    plain(anchor).mkdir(exist_ok=True)
    with TemporaryDirectory(dir=anchor) as tmp:
        root = Path(tmp)
        vault, images = root/"private",root/"delivered"
        key = bytes(range(32))
        bind = dict(freeze="a"*40, seed_sha256=digest(key), count=COUNT)
        # Synthetic sampler stub only. No project plan, secret seed or station list is opened.
        def fake_draw(seed, dev, spans):
            require_release()  # resolved only in the isolated test binding
            return [{"site":str(i)} for i in range(5)]

        slots = {str(i):dict(orbit=i, lat=i+.5) for i in range(6)}
        stub = SimpleNamespace(CFG=dict(development=dict(site="5"), seed_sha256=digest(key),
                               held_count=5, stations=dict(latitude_edges_deg=list(range(6)))),
                               draw=fake_draw,eligible=lambda spans:slots)
        need(len(select(key,dict.fromkeys(range(436)),stub)) == 5, "synthetic draw binding")
        calls = []
        cases = list(range(1,6))

        def fake(_,i):
            calls.append(i)
            if calls == [1,2,3]:
                raise InterruptedError("test")
            return f"image{i}".encode(),f"truth{i}".encode(),dict(ok=True)

        def rejects(fn):
            try:
                fn()
            except ValueError:
                return
            raise AssertionError("expected refusal")

        rejects(lambda: select(b"bad",dict.fromkeys(range(436)),stub))
        try:
            batch(vault,images,bind,cases,nullcontext,fake)
        except InterruptedError:
            pass
        need(calls == [1,2,3] and not images.exists(), "premature release")
        rejects(lambda: batch(vault,images,dict(bind,freeze="b"*40),cases,nullcontext,fake))
        (vault/"3").mkdir()
        (vault/"3/image.npz.partial").write_bytes(b"ima")
        stamp = batch(vault,images,bind,cases,nullcontext,fake)
        need(calls == [1,2,3,3,4,5], "resume")
        need(batch(vault,images,bind,cases,nullcontext,fake) == stamp and len(calls) == 6, "second run")
        need(batch(vault,images,bind) == stamp, "verification")
        score = root/"artificial-score"
        score.write_bytes(b"artificial scoring complete")
        dst = root/"artificial-disclosure"
        args = SimpleNamespace(confirm_scored=False,score_file=score,score_sha=digest(read(score)),
                               manifest_sha=stamp,disclose_to=dst,seed=root/"mock-seed")
        rejects(lambda: disclose(args,vault,images,bind,key))
        args.confirm_scored = True
        args.manifest_sha = "0"*64
        rejects(lambda: disclose(args,vault,images,bind,key))
        args.manifest_sha = stamp
        disclose(args,vault,images,bind,key)
        need(bytes.fromhex(json.loads(read(dst))["seed_hex"]) == key, "disclosure")
        (images/"2/image.npz").write_bytes(b"damaged")
        rejects(lambda: batch(vault,images,bind))
        rejects(lambda: batch(vault,images,bind,cases,nullcontext,fake))
        need(len(calls) == 6, "must not regenerate sealed case")
    print("Synthetic checkpoint, resume, isolation, disclosure and corruption checks passed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="action",required=True)
    subs.add_parser("self-test")
    for cmd in ("generate","verify","disclose"):
        q = subs.add_parser(cmd)
        for name in ("root","images","private"):
            q.add_argument("--"+name, type=Path, required=True)
        q.add_argument("--seed","--seed-path", type=Path, required=True,
                       help="original owner-held 32-byte seed path (verify never reads it)")
        q.add_argument("--windows-sha","--windows-sha256","--window-sha",required=True)
        q.add_argument("--freeze-sha",required=True,help="full Git commit, or SHA-256 of --freeze file")
        q.add_argument("--freeze",type=Path)
        if cmd == "generate":
            q.add_argument("--confirm-release",action="store_true",required=True)
        if cmd == "disclose":
            q.add_argument("--manifest-sha",required=True)
            q.add_argument("--score-file",type=Path,required=True)
            q.add_argument("--score-sha",required=True)
            q.add_argument("--confirm-scored",action="store_true",required=True)
            q.add_argument("--disclose-to",type=Path,required=True)
    args = p.parse_args()
    if args.action == "self-test":
        self_test()
    else:
        owner(args)


if __name__ == "__main__":
    main()
