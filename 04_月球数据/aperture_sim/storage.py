"""Two groups, one authorization and one manifest. Only then publish either image set."""
import json

from next_sim import release14 as old
from eimmart_sim.recipes import signature
from eimmart_sim.release20 import sha
from .selection import GROUPS, N, need

digest, encode, once, plain, read = old.digest, old.encode, old.once, old.plain, old.read
KEYS = tuple(str(i+1) for i in range(N))
GROUP_FILES = ("binding.json", "manifest.json", "published.json")
CASE_FILES = ("image.npz", "truth.npz", "checks.json")


def inventory(path, folders=(), files=(), complete=False):
    """Reject extra entries, redirections and stale partials. Never follow a link."""
    p = plain(path)
    names = set()
    if p.exists():
        need(p.is_dir(), "directory required")
        for f in p.iterdir():
            name = f.name
            if name in folders:
                need(plain(f).is_dir(), "bad directory")
            else:
                key = name.removesuffix(".partial")
                need(key in files and plain(f).is_file() and f.stat().st_nlink == 1
                     and (key == name or not (p/key).exists()), "unexpected entry "+name)
            names.add(name)
    need(not complete or names == set(folders) | set(files), "incomplete "+p.name)


def reserve(vault, images, binding, verify=False):
    """Reserve both seed commitments together, before any draws. Single writer only."""
    lock = vault/"binding.json"
    if not lock.exists():
        need(not verify, "missing authorization")
        inventory(vault, files=("binding.json",))
        inventory(images)
    inventory(vault, (*GROUPS, "checkpoints"), GROUP_FILES)
    inventory(images, GROUPS)
    once(lock, encode(binding), verify)


def _group(vault, group, binding, cases, sealed, context, render):
    d = vault/"checkpoints"/group
    inventory(d, KEYS, GROUP_FILES, (d/"published.json").exists())
    lock = d/"binding.json"
    if not lock.exists():
        inventory(d, files=("binding.json",))
    if cases is None:
        recipes_hash = sha(json.loads(read(lock))["recipes_sha256"])
    else:
        need(len(cases) == N, "incomplete group")
        recipes_hash = signature(cases)
    bind = dict(trial="E022", group=group, count=N, authorization_sha256=digest(encode(binding)),
                seed_sha256=binding["seed_sha256"][group], recipes_sha256=recipes_hash)
    once(lock, encode(bind), sealed)
    job = digest(encode(bind))
    manifest = d/"manifest.json"
    sealed = sealed or manifest.exists() or (d/"published.json").exists()
    records, missing = {}, []
    for i in range(1, N+1):
        slot = d/str(i)
        inventory(slot, files=CASE_FILES, complete=sealed)
        if (slot/"checks.json").exists():
            records[i] = old.receipt(d, i, job)
        else:
            need(not sealed, "missing sealed checkpoint")
            missing.append(i)
    if missing:
        need(cases is not None and context and render, "no renderer")
        with context() as cams:
            for i in missing:
                image, truth, checks = render(cams, cases[i-1])
                slot = d/str(i)
                once(slot/"image.npz", image)
                once(slot/"truth.npz", truth)
                once(slot/"checks.json", encode(dict(index=i, job=job, image_sha256=digest(image),
                     truth_sha256=digest(truth), diagnostics=checks)))
                records[i] = old.receipt(d, i, job)
    raw = encode(dict(job=job, cases=[records[i] for i in range(1, N+1)]))
    once(manifest, raw, sealed)
    return bind, digest(raw), records


def batch(vault, images, binding, cases=None, context=None, render=None):
    """Generate or strictly verify ten cases. A completed checkpoint is never rendered again."""
    verify = cases is None
    reserve(vault, images, binding, verify)
    manifest, done = vault/"manifest.json", vault/"published.json"
    delivered = verify or done.exists()
    sealed = delivered or manifest.exists()
    if not sealed:
        inventory(images)
        need(not any((vault/g).exists() or (vault/"checkpoints"/g/"published.json").exists()
                     for g in GROUPS), "premature delivery or missing manifest")
    if not verify:
        need(set(cases) == set(GROUPS), "two groups required")
    inventory(vault/"checkpoints", GROUPS, complete=sealed)
    work = {}
    for g in GROUPS:
        work[g] = _group(vault, g, binding, None if verify else cases[g], sealed, context, render)

    groups = {g: dict(manifest_sha256=stamp, cases=[records[i] for i in range(1, N+1)])
              for g, (_, stamp, records) in work.items()}
    raw = encode(dict(trial="E022", job=digest(encode(binding)), groups=groups, count=2*N))
    once(manifest, raw, sealed)
    stamp = digest(raw)
    for g in GROUPS:
        d = vault/"checkpoints"/g
        bind, expected, records = work[g]
        labels = vault/g
        inventory(labels, KEYS, complete=delivered)
        for k in KEYS:
            inventory(labels/k, files=("truth.npz",), complete=delivered)
            truth = read(d/k/"truth.npz")
            need(digest(truth) == records[int(k)]["truth_sha256"], "stale private truth")
            once(labels/k/"truth.npz", truth, delivered)
        # All private manifests already exist. E014 rechecks them and publishes images
        # without any renderer or opportunity to recover missing sealed checkpoints.
        got = old.batch(d, images/g, bind, None if delivered else ())
        need(got == expected, "group manifest drift")
        inventory(d, KEYS, GROUP_FILES, True)
    inventory(images, GROUPS, complete=True)
    once(done, encode(dict(manifest_sha256=stamp, published=2*N)), delivered)
    inventory(vault, (*GROUPS, "checkpoints"), GROUP_FILES, True)
    return stamp
