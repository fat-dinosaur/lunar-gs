"""R349 只读验签与整根归位。与 R340 共用核验过的校准、R278 和旧视差读取。"""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
HELPER = HERE.parent / "R340" / "inputs.py"
if hashlib.sha256(HELPER.read_bytes()).hexdigest() != (
        "3ee9820168400cb7fd758e2d66e62d4e365f8056ba019b180d097304730ec333"):
    raise ValueError("R340/inputs.py")
sys.path.insert(0, str(HELPER.parent))
from inputs import (BASE, CX, CY, F, FB, H, REPO, W, addresses, checked, count,
                    locate, need, peak, slope, unpack, views)

LOCK = "3a0fb7ea2e2db83188ab3613e288bf6a443aea88d344bdd81e627935db5d5749"
STARTS = "5e24ff307637262552447413daba60f1a3679919922f31f6ba43e18701332953"
PAIR = "c2457096984f81411180c4e038fc9f151e56e14432efdf6e0f7bae68d23e2d55"
NATIVE = ("local", "paths")
ARMS = tuple(p+t for p in ("", "both_", "geo_", "alpha_") for t in NATIVE)
KEYS = ("xyz", "quat", "scale", "alpha", "gray")


def seal(base):
    archive = HERE.parents[1] / "records/E066"
    run, init = base/"run", base/"paired"
    lock = json.loads(checked(archive/"predictions.json", LOCK))
    birth = json.loads(checked(archive/"starts.json", STARTS))
    checked(run/"predictions.json", LOCK)
    checked(init/"starts.json", STARTS)
    need(lock["starts"] == STARTS and birth["source"] == PAIR, "reference chain")
    need(set(birth["files"]) == set(lock["cases"]) == set(ARMS), "arms")
    need(lock["config"]["code"] == birth["code"], "sources")
    for name, sha in birth["code"].items():
        checked(REPO/name, sha)
    for name, sha in lock["files"].items():
        checked(run/name, sha)
    expected = {}
    for name in ARMS:
        key = name + "/predictions.json"
        expected[key] = lock["cases"][name]
        sub = json.loads(checked(run/key, expected[key]))
        cfg = sub["config"]
        need(cfg["camera"] == dict(height=H, width=W, fx=F, fy=F, cx=CX, cy=CY,
                                   base=BASE), "camera")
        need(cfg["method"] == ["adaptive"] and cfg["inputs"] == PAIR and
             cfg["initial"] == birth["files"][name], "input")
        need(all(birth["code"][n] == h for n, h in cfg["code"].items()), "config")
        checked(init/(name+".npz"), cfg["initial"])
        expected.update({name+"/"+k: h for k, h in sub["files"].items()})
    need(expected == lock["files"], "nested lock")
    return birth, lock


def verify_rig(polar):
    pair = unpack(polar/"run/inputs/A_30.npz", PAIR, ("left", "right", "K", "baseline_m"))
    k = np.array([[F, 0, CX+326], [0, F, CY+408], [0, 0, 1]])
    need(np.array_equal(pair["K"], k) and float(pair["baseline_m"]) == BASE, "rig")
    return [np.sqrt(pair[t][408:793, 326:1607].astype(np.float32)/4095)
            for t in ("left", "right")]


def codes(a):
    keys, d, err = locate(a["xyz"])
    g, cov_error = slope(a)
    need(np.all(a["scale"] > 0) and np.all((a["alpha"] > 0) & (a["alpha"] <= 1)),
         "scale / alpha")
    idx = np.full(H*W, -1, dtype=int)
    idx[keys] = np.arange(len(keys))
    return dict(keys=keys, d=d, slope=g, idx=idx, data=a), err, cov_error


def inspect(base, polar):
    birth, lock = seal(base)
    left, right = verify_rig(polar)
    check = dict(sources=len(birth["code"]), run_files=len(lock["files"]), arms={})
    arms = {}
    for name in ARMS:
        a = unpack(base/"paired"/(name+".npz"), birth["files"][name], KEYS)
        arm, err, cov = codes(a)
        if name in NATIVE:
            v, u = np.divmod(arm["keys"], W)
            gray = .5*(left[v, u]+right[v, u-arm["d"]])
            need(np.array_equal(gray, a["gray"]), "native grey " + name)
            need(len(v) == birth["arms"][name]["accepted"], "accepted")
        sub = name+"/adaptive/init.npz"
        disk = unpack(base/"run"/sub, lock["files"][sub], KEYS+("id",))
        key, d, err2 = locate(disk["xyz"])
        need(np.array_equal(key, arm["keys"]) and np.array_equal(d, arm["d"])
             and np.array_equal(disk["id"], np.arange(len(key))), "init " + name)
        delta = {k: peak(a[k]-disk[k]) for k in KEYS}
        need(max(delta.values()) < 2e-5, "reload")
        check["arms"][name] = dict(n=len(key), max_projection_px=err,
                                   reload_max_px=err2, max_cov_px2=cov, reload=delta)
        arms[name] = arm

    x, y = (arms[n] for n in NATIVE)
    common = np.intersect1d(x["keys"], y["keys"])
    need(len(common) == birth["paired"], "paired")
    for name, other in (NATIVE, NATIVE[::-1]):
        for prefix in ("both_", "alpha_", "geo_"):
            now = arms[prefix+name]
            need(np.array_equal(now["keys"], common), "intersection order")
            for field in KEYS:
                swap = (prefix != "both_" and field == "alpha"
                        or prefix == "geo_" and field == "gray")
                src = arms[other if swap else name]
                expected = src["data"][field][src["idx"][common]]
                need(np.array_equal(now["data"][field], expected), prefix+name+" "+field)
    a, b = arms["both_local"], arms["both_paths"]
    diff = {k: np.any(a["data"][k] != b["data"][k], axis=1) if k not in ("alpha", "gray")
            else a["data"][k] != b["data"][k] for k in KEYS}
    changed = a["d"] != b["d"]
    need(np.array_equal(changed, diff["xyz"]) and
         np.array_equal(changed, a["data"]["xyz"][:, 2] != b["data"]["xyz"][:, 2]),
         "integer disparity != centre")
    for key, pick in (("z", changed), ("alpha", diff["alpha"]), ("gray", diff["gray"])):
        need(count(pick) == birth["changed_"+key], "lock count")
    check["common"] = change_types(a, b, np.arange(len(common)))
    check["unique"] = {t: len(arms[t]["keys"])-len(common) for t in NATIVE}
    return arms, lock, check


def change_types(a, b, ix):
    """同一左射线上，整数视差、离散斜率和两个外观参数各自的改变量。"""
    dz = a["d"][ix] != b["d"][ix]
    ds = a["slope"][ix] != b["slope"][ix]
    da = a["data"]["alpha"][ix] != b["data"]["alpha"][ix]
    dc = a["data"]["gray"][ix] != b["data"]["gray"][ix]
    gap, num = np.unique((b["d"][ix]-a["d"][ix])[dz], return_counts=True)
    return dict(n=len(ix), depth=count(dz), same_z_new_slope=count(~dz & ds),
                changed_z_new_slope=count(dz & ds), gray=count(dc), alpha=count(da),
                same_z_new_gray=count(~dz & dc), same_z_new_alpha=count(~dz & da),
                same_all=count(~(dz | ds | da | dc)),
                disparity_changes={str(k): int(n) for k, n in zip(gap, num)})
