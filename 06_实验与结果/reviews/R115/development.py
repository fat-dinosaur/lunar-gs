"""No external files, randomness or custody. Only the four published development groups."""
from pathlib import Path
import os
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = ROOT/"06_实验与结果/replication/E026"
sys.path[:0] = list(map(str, (HERE, SOURCE, ROOT/"04_月球数据", ROOT/"05_算法代码")))
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS",
          "OMP_THREAD_LIMIT", "BLIS_NUM_THREADS"):
    os.environ[k] = "1"
os.environ.update(MKL_CBWR="AVX2", MKL_DYNAMIC="FALSE")
import predict26
import numpy as np
from relief_fission.private import generate, _stream
from relief_fission.public import factor
from measure import METHODS, canonical, require
from batch import run, compare, pretty, sha, emit, table
import json

DEV = bytes(range(32))
FREEZE = "a555ff3ee42d5099b9767c1e0544eb8ef90b35c822cd508126c6123eeaf6e3f4"
PRED = "1a3584de1f1ae24fa0e12491c6dba3fde31de46579efda1a4ff8a458259d8e6a"
SUMMARY = "5242b2c28339f8545cb8e0c35aca335486b878a83fbc305982b2ee3ec2b09ea3"


def simulate():
    lock = (SOURCE/"freeze.json").read_bytes()
    require(sha(lock) == FREEZE and tuple(json.loads(lock)["methods"]) == METHODS, "public software")
    for rel, pin in json.loads(lock)["source"].items():
        require(sha((ROOT/rel).read_bytes()) == pin, rel)
    f = 2*np.pi*np.arange(65)/65
    r = 1.5*np.sqrt(330/201670.)*(16+12*np.cos(f)+2*np.cos(2*f))
    mix = np.sqrt((1+r**2)/2.)
    worlds = {}
    for g in range(4):
        for t in generate(DEV, g):
            trials = [t]
            if t["regime"] == "nominal":
                e = factor(_stream(DEV, g, t["family"], "xi").standard_normal((65, 65)))
                mid = np.fft.ifft(np.fft.fft(e, axis=1)*mix, axis=1).real
                trials.append(dict(t, y=t["y"]-e+mid, regime="middle"))
            for u in trials:
                src = u["y"].tobytes()+u["zeta"].tobytes()
                worlds[sha(src)] = (g, u, src)
    require(len(worlds) == 48, "distinct observations")
    ids = {f"{j:04d}": k for j, k in enumerate(sorted(worlds))}
    commitment = sha(canonical(dict(id="E026", development=True, freeze=FREEZE,
                                    master=sha(b"E026/seed/v1\0"+DEV))))
    dataset = sha(canonical(dict(id="E026", commitment=commitment, files=ids)))
    samples, hashes = [], {}
    for idx, sig in ids.items():
        g, t, src = worlds[sig]
        raw = predict26.infer(src)
        samples.append((idx, g, t, raw))
        hashes[idx] = sha(raw)
    pred = sha(canonical(dict(id="E026", input=dataset, files=hashes)))
    print("dev prediction", pred, flush=True)
    require(pred == PRED, "prediction digest")
    return samples


def original(samples):
    # The target comparison is made in memory only, after the independent tally.
    import score26
    rows, weights = [], []
    for idx, g, t, raw in samples:
        data, meta = score26.scene(idx, g, t, raw)
        rows.extend(data)
        weights.extend(meta)
    rows.sort(key=lambda r: tuple(r[k] for k in ("group", "family", "regime", "method")))
    groups, scores = score26.summarize_all(rows, 4, True)
    return {"scenes.csv": score26.table(rows), "trials.csv": score26.table(groups),
            "weights.csv": score26.table(weights), "summary.json": canonical(scores)}


def main(save):
    samples = simulate()
    own, extra, support, endpoint = run(samples, True)
    s = own["summary"]
    print("independent", extra, s["votes"], s["sign"], flush=True)
    reference = original(samples)
    comparison = compare(own, reference)
    print("dev summary", sha(reference["summary.json"]), "mismatches", len(comparison["failures"]))
    require(sha(reference["summary.json"]) == SUMMARY, "summary digest")
    data = dict(freeze=FREEZE, prediction=PRED, comparison=comparison, diagnostics=extra,
                **{k: s[k] for k in ("votes", "pairs", "sign", "passed", "failures", "upper")})
    for name, artifact in (("development.json", pretty(data)), ("development_groups.csv", table(support)),
                           ("development_endpoints.csv", table(endpoint))):
        emit(HERE/name, artifact, save)
    require(not comparison["failures"], "disagreement recorded")


if __name__ == "__main__":
    require(sys.flags.isolated and sys.dont_write_bytecode and sys.argv[1:] in ([], ["--save"]), "arguments")
    main(len(sys.argv) == 2)
