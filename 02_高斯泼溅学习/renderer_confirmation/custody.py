"""Custodian-only operations. Never import this module in inference or blind verification."""
import argparse
import importlib.util
import itertools
import json
from pathlib import Path
import sys

from common import (CFG, DEV_KEY, Ed25519PrivateKey, FLOAT, checksum, encoded, image_record,
                    locked, np, phase_size, put, require, separate, sha, signature)

KINDS = ("P", "M", "F")
CONDITIONS = tuple(itertools.product(CFG["angles"], CFG["diameters_m"], (0, 1)))


def generator(repo):
    file = repo/"05_算法代码/src/lunargs/terrain.py"
    require(checksum(file) == CFG["terrain_sha256_lf"], "generator changed")
    spec = importlib.util.spec_from_file_location("e009_terrain", file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def validate_roster(seeds, phase):
    require(type(seeds) is list and len(seeds) == phase_size(phase)
            and all(type(s) is int for s in seeds) and len(set(seeds)) == len(seeds),
            "wrong roster count, type or duplicates")
    if phase == "development":
        require(seeds == CFG["development"], "development is fixed to the permitted pair")
    else:
        rule = CFG["formal"]
        require(all(rule["low"] <= s < rule["high_exclusive"] for s in seeds), "outside range")


def noise_number(seed, diameter):
    value = (int(seed) << CFG["noise_shift"]) + int(diameter)
    require(0 <= value < 2**64 and diameter < 2**CFG["noise_shift"], "noise index overflow")
    return value


def records(seeds, phase):
    validate_roster(seeds, phase)
    secret = signature(["E009-custody", phase, seeds])
    rows = []
    for b, seed in enumerate(seeds):
        for angle, diameter, changed in CONDITIONS:
            for kind in KINDS:
                label = dict(block=b, angle=angle, diameter=diameter, changed=changed, world=kind)
                code = signature(["E009-blind-order", secret, label])
                rows.append(label | dict(id=code))
    require(len({r["id"] for r in rows}) == len(rows), "duplicate token")
    return sorted(rows, key=lambda r: r["id"])


def terrain_for(terrain, seed, diameter):
    return terrain.Terrain.make(seed, diameter, n=CFG["n"], gsd_m=CFG["gsd_m"])


def observe(terrain, scene, seed, row):
    sensor = terrain.Sensor(subpixels=CFG["subpixels"], detector_sigma_px=CFG["detector_sigma_px"],
                            noise_sd=CFG["noise_sd"])
    angle = row["angle"]
    _, noisy = scene.observe(row["world"], (-angle, angle), sensor=sensor,
                             noise_seed=noise_number(seed, row["diameter"]),
                             sun_offsets_deg=((0, 0), CFG["light_offsets_deg"][row["changed"]]))
    return np.ascontiguousarray(noisy, dtype=FLOAT).tobytes()


def generate(repo, inbox, private, signing, phase, authority=None):
    separate(inbox, private, signing)
    seal = locked()
    if phase == "development":
        require(authority is None, "no selection file in development")
        seeds = CFG["development"]
    else:
        require(phase == "formal" and authority is not None, "custodian release required")
        release = json.loads(authority.read_bytes())
        require(set(release) == {"study", "action", "freeze", "seeds"}
                and release["study"] == "E009" and release["action"] == "generate"
                and release["freeze"] == seal, "generation not released")
        seeds = release["seeds"]
    rows = records(seeds, phase)
    key_file = signing/"prediction.key"
    if phase == "development":
        key = Ed25519PrivateKey.from_private_bytes(DEV_KEY)
    elif key_file.exists():
        raw = key_file.read_bytes()
        require(raw != DEV_KEY, "test key forbidden")
        key = Ed25519PrivateKey.from_private_bytes(raw)
    else:
        require(not (private/"ledger.json").exists() and not (inbox/"index.json").exists(),
                "lost signer key")
        key = Ed25519PrivateKey.generate()
    pub = key.public_key().public_bytes_raw().hex()
    ledger = dict(study="E009", phase=phase, freeze=seal, seeds=seeds, rows=rows, public_key=pub)
    put(key_file, key.private_bytes_raw())
    put(private/"ledger.json", encoded(ledger))
    terrain = generator(repo)
    jobs = []
    # Write in blinded order so creation times do not disclose world membership.
    for row in rows:
        seed = seeds[row["block"]]
        scene = terrain_for(terrain, seed, row["diameter"])
        data = observe(terrain, scene, seed, row)
        put(inbox/"frames"/(row["id"]+".bin"), data)
        jobs.append(image_record(row["id"], row["angle"], data))
    index = dict(study="E009", phase=phase, freeze=seal, public_key=pub,
                 private_commit=signature(ledger), jobs=jobs)
    require(seal == locked(), "source changed during generation")
    put(inbox/"index.json", encoded(index))
    return dict(input_release=signature(index), public_key=pub, private_commit=signature(ledger),
                jobs=len(jobs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=("development", "formal"))
    for k in ("repo", "inbox", "private", "signing"):
        ap.add_argument("--"+k, type=Path, required=True)
    ap.add_argument("--authority", type=Path)
    print(json.dumps(generate(**vars(ap.parse_args())), indent=2))
