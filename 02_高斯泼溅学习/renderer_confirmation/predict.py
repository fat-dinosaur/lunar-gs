"""Label-blind two-shard CPU predictor. No generator, ledger or scorer dependency."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time

from common import (ARMS, CFG, FACT, FLOAT, SHAPE, STEPS, Ed25519PrivateKey, approval,
                    load_index, locked, np, put, read_frame, require, separate, sha, signature)
from bundle import (header_base, inspect, map_hashes, pack, path_for, public_key,
                    unpack, validate_checks)


def signer(folder, index):
    key = Ed25519PrivateKey.from_private_bytes((folder/"prediction.key").read_bytes())
    require(key.public_key().public_bytes_raw().hex() == index["public_key"], "wrong signing key")
    return key


def solve(scene, order):
    """One immutable scan, twenty independent trajectories, canonical output slots."""
    z0, c0 = scene.z0.numpy().copy(), scene.c0.numpy().copy()
    start_sha = sha(z0.tobytes()+c0.tobytes())
    z0_sha = sha((z0*CFG["gsd_m"]).astype(FLOAT).tobytes())
    maps = np.full(SHAPE, np.nan, dtype=FLOAT)
    audit = [None]*len(ARMS)
    for i in order:
        t0 = time.perf_counter_ns()
        try:
            result = scene.fit(*ARMS[i], 1, 1, checkpoints=STEPS)
            pair = np.stack([result[s] for s in STEPS])
            require(pair.shape == SHAPE[1:] and pair.dtype == FLOAT, "solver contract")
            if not np.isfinite(pair).all():
                raise ArithmeticError("nonfinite checkpoint")
            maps[i] = pair
            status = "ok"
        except ArithmeticError:
            status = "numeric"
        elapsed = time.perf_counter_ns()-t0
        require(sha(scene.z0.numpy().tobytes()+scene.c0.numpy().tobytes()) == start_sha,
                "mutated initial state")
        audit[i] = dict(fit_ns=elapsed, status=status, maps=map_hashes(maps[i]))
    return dict(start_sha=start_sha, z0_sha=z0_sha, arms=audit), maps


def worker(shard, positions, index, inbox, pred, signing):
    require(__debug__ and locked() == index["freeze"], "worker source or assertion drift")
    sys.path.insert(0, str(FACT))
    from solver import Scene, torch
    from tests import run
    import psutil

    require(torch.get_num_threads() == torch.get_num_interop_threads() == 1, "thread limit")
    checks = run()
    validate_checks(checks)
    key, public = signer(signing, index), public_key(index)
    release = signature(index)
    proc = psutil.Process()
    for pos in positions:
        require(pos % CFG["workers"] == shard, "wrong worker assignment")
        job = index["jobs"][pos]
        frames = read_frame(inbox, job)
        start = time.perf_counter_ns()
        scene = Scene(frames, job["angle"])
        setup = time.perf_counter_ns()-start
        stats, grids = solve(scene, job["order"])
        memory = proc.memory_info()
        head = header_base(release, job, pos) | stats | dict(
            checks=checks, peak_bytes=getattr(memory, "peak_wset", memory.rss), setup_ns=setup)
        data = pack(key, head, grids)
        unpack(public, data, release, job, pos)
        put(path_for(pred, job), data)
    require(locked() == index["freeze"], "source changed in worker")
    return len(positions)


def predict(phase, inbox, pred, signing, input_release, authority=None, dev_limit=None):
    separate(inbox, pred, signing)
    approval(phase, authority, "predict", input_release=input_release)
    require(dev_limit is None or (phase == "development" and dev_limit > 0), "no partial formal run")
    index = load_index(inbox, phase, input_release)
    key = signer(signing, index)
    pending = inspect(index, inbox, pred, resume=True)
    todo = pending[:dev_limit]
    if todo:
        n = CFG["workers"]
        with ProcessPoolExecutor(max_workers=n, mp_context=mp.get_context("spawn")) as pool:
            tasks = [pool.submit(worker, k, [i for i in todo if i % n == k], index, inbox,
                                 pred, signing) for k in range(n)]
            require(sum(t.result() for t in tasks) == len(todo), "incomplete workers")
    require(load_index(inbox, phase, input_release) == index, "release changed during fitting")
    if len(todo) < len(pending):
        return dict(development_pending=len(inspect(index, inbox, pred, resume=True)))
    return inspect(index, inbox, pred, signing_key=key)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=("development", "formal"))
    for k in ("inbox", "pred", "signing"):
        ap.add_argument("--"+k, type=Path, required=True)
    ap.add_argument("--authority", type=Path)
    ap.add_argument("--input-release", required=True)
    ap.add_argument("--dev-limit", type=int)
    print(json.dumps(predict(**vars(ap.parse_args())), indent=2))
