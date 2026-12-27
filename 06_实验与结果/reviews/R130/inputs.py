"""Read-only reconstruction of the 26 disclosed E027 observations selected by R125."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
            "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["MKL_CBWR"] = "AVX2"
os.environ["MKL_DYNAMIC"] = "FALSE"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PUB = HERE.parents[1]/"replication"/"E027"
GUARD = HERE.parent/"R124"/"guard.csv"
GEOM = HERE.parent/"R125"/"geometry.jsonl"
SHORT = HERE.parent/"R125"/"witness.csv"
sys.path[:0] = [str(HERE), str(ROOT/"04_月球数据"), str(ROOT/"05_算法代码")]
import numpy as np
from verify import source_hash


def require(value, name):
    if not value:
        raise ValueError(name)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def table(path, accept, size):
    with path.open(encoding="utf-8-sig", newline="") as src:
        rows = [row for row in csv.DictReader(src) if accept(row)]
    require(len(rows) == len({a["case"] for a in rows}) == size, path.name)
    return {a["case"]: a for a in rows}


def sources():
    names = ["freeze", "commitment", "input", "prediction", "reveal", "receipt"]
    paths = [PUB/(k+".json") for k in names]
    info = {k: json.loads(p.read_bytes()) for k, p in zip(names, paths, strict=True)}
    require(all(z["id"] == "E027" for z in info.values()), "wrong experiment")
    for child, parent in zip(names[1:], ["freeze", "commitment", "input", "prediction", "prediction"]):
        require(info[child][parent] == digest((PUB/(parent+".json")).read_bytes()), child)
    master = bytes.fromhex(info["reveal"]["master"])
    require(len(master) == 32 and not info["commitment"]["development"] and
            digest(b"E027/seed/v1\0"+master) == info["commitment"]["master"], "disclosure")
    locked = {p: h for p, h in info["freeze"]["source"].items() if p.endswith(".py")}
    for p, h in locked.items():
        source = (ROOT/p).resolve()
        require(source.is_relative_to(ROOT) and "local" not in source.relative_to(ROOT).parts, p)
        require(digest(source.read_bytes()) == h, p)
    files = {}
    for stem in ("scenes", "weights"):
        files[stem] = PUB/"tables"/(stem+"_01.csv")
        require(info["receipt"]["files"][stem+".csv"] == digest(files[stem].read_bytes()), stem)
    allpaths = paths+list(files.values())+[GUARD, GEOM, SHORT]
    index = {p.relative_to(ROOT).as_posix(): source_hash(p) for p in allpaths}
    return master, info["input"]["files"], files, dict(sha256=index, frozen_python=len(locked))


def rows():
    master, hashes, files, provenance = sources()
    gap = table(GUARD, lambda a: a["why"] == "gap", 26)
    short = table(SHORT, lambda a: True, 26)
    scenes = table(files["scenes"], lambda a: a["method"] == "strict" and
                   a["regime"] in ("middle", "stress") and a["family"] != "smooth" and
                   a["action"] == "0" and a["why"] == "gap", 26)
    weights = table(files["weights"], lambda a: a["method"] == "strict", 768)
    saved = [json.loads(line) for line in GEOM.read_text(encoding="ascii").splitlines()]
    geo = {g["case"]: g for g in saved}
    require(len(saved) == 26 and geo.keys() == gap.keys() == scenes.keys() == short.keys(),
            "case mismatch")
    for k in sorted(gap):
        mat, s, a, w = geo[k], scenes[k], gap[k], weights[k]
        require(mat["input_sha"] == hashes[k] and mat["group"] == int(s["group"]), k)
        require(all(s[h] == a[h] == mat[h] for h in ("regime", "family")), k)
        require(s["family"] == "rough" and all(float(w[f"w{i}"]) == 0 for i in range(5)), k)
        require(w["names"] == "detail|boost|east_boost|x6|waves" and
                w["waves"] == "|".join(map(str, mat["waves"])), k)
        require(json.loads(a["slopes"])[2] == mat["ell_run"] and
                float(a["energy"]) == mat["energy_run"] and
                float(a["gap"]) == mat["max_gap_run"] < 0, k)
        yield master, mat, s, a, short[k], provenance


def observation(master, mat):
    # The public simulation module is pinned in E027/freeze.json. Restrict the
    # generator to the requested family/group. Only y leaves this function.
    from relief_fission import private as sim
    from relief_fission.public import factor
    g, family = mat["group"], mat["family"]

    def stream(role):
        return sim._stream(master, g, family, role)

    field = sim._terrain(stream("terrain"), family)
    rng = stream("plane")
    plane = rng.uniform(-5., 5.)
    east, south = rng.uniform(-.10, .10, 2)
    plane = plane+east*sim._E+south*sim._S
    xi = stream("xi").standard_normal((65, 65))
    zeta = stream("zeta").standard_normal((65, 65))
    if mat["regime"] == "middle":
        f = 2*np.pi*np.arange(65)/65
        ratio = 1.5*np.sqrt(330/201670.)*(16+12*np.cos(f)+2*np.cos(2*f))
        nominal = factor(xi)
        mid = np.fft.ifft(np.fft.fft(nominal, axis=1)*np.sqrt((1+ratio**2)/2.), axis=1)
        require(abs(mid.imag).max() < 1.e-11, "nonreal")
        y = field+plane+nominal-nominal+mid.real
    else:
        require(mat["regime"] == "stress", "regime")
        y = field+plane+sim._stress(xi)
    raw = y.astype("<f8").tobytes()+zeta.astype("<f8").tobytes()
    require(digest(raw) == mat["input_sha"], ("observation", mat["case"]))
    return y


def reconstruct():
    for master, mat, scene, guard, short, _ in rows():
        from morph_linear import calibrated, power, ACTIVE
        y = observation(master, mat)
        b, d, bounds, meta = calibrated(y, "calibrated", ACTIVE)
        z = np.concatenate((b[None], d))
        require(z.shape == (6, 65, 65) and digest(z.astype("<f8").tobytes()) ==
                mat["grids_sha"], ("grids", mat["case"]))
        require(meta["waves"] == mat["waves"] and meta["interval"] ==
                [float(scene["lo"]), float(scene["hi"])], "screen")
        energy = meta["energy_raw"]-power.CORRECTION
        require(bounds.tolist() == json.loads(guard["slopes"]) and
                energy == float(guard["energy"]), ("thresholds", mat["case"]))
        upper = power.upper_rms(y, *meta["interval"])
        require(upper > 0 and np.isfinite(upper), "upper_rms")
        yield mat, guard, short, z, bounds, max(0., energy), upper


if __name__ == "__main__":
    print("frozen Python files", sources()[-1]["frozen_python"])
    for mat, raw, short, z, a, L, U in reconstruct():
        from morph_linear.contrasts import triple
        T = triple(z[1:]).reshape(15, -1) @ z.reshape(6, -1).T
        v = np.array([mat["legacy"][0], *mat["legacy"][1]])
        slack = T@v-a.ravel()
        slack[:10] -= T[:10, 0]
        print(mat["case"], len(mat["waves"]), "min slack by row", slack.reshape(3, 5).min(axis=1))
