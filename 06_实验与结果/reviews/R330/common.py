"""仅固定专树、单幅 T11 双目开发输入和本地上游依赖。"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT / "local/r330"
SCENE = BASE / "scene"
GS = BASE / "upstream"
DGR = ROOT.parent / "photometric/local/official_probe/objects"
RUNTIME = ROOT.parents[1] / "runtime/verified-gpu"
PLY = BASE / "plysrc/site-packages"
SOURCE = ROOT.parent / "dec29-polar/local/polar/run/inputs/A_30.npz"
PIN = json.loads((HERE/"upstream.json").read_bytes())
FINAL = 1201
SAVES = (1, 601, FINAL)


def need(test, label):
    if not test:
        raise ValueError(label)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, data):
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)+"\n"
    if path.exists():
        need(path.read_text(encoding="utf-8") == text, "changed "+path.name)
    else:
        with path.open("x", encoding="utf-8", newline="\n") as f:
            f.write(text)


def check_env():
    lock = json.loads((ROOT/"05_算法代码/official_probe/lock.json").read_bytes())
    need(lock["parent"] == PIN["pipeline"] and lock["rasterizer"] == PIN["rasterizer"], "E012")
    evidence = (ROOT/"05_算法代码/official_probe/evidence.json").read_text(encoding="utf-8")
    need(all(h in evidence for h in PIN["objects"].values()), "E012 binary identity")
    for k, value in PIN["source"].items():
        need(sha(GS/k) == value, k)
    for k, value in PIN["objects"].items():
        need(sha(DGR/"diff_gaussian_rasterization"/k) == value, k)
    need(sha(PLY/"plyfile.py") == PIN["plyfile_sha256"] and
         sha(BASE/"dgr_LICENSE.md") == PIN["dgr_license"], "local dependencies")


def check_scene():
    meta = json.loads((BASE/"scene.json").read_bytes())
    for name, expected in meta["files"].items():
        need(sha(SCENE/name) == expected, "scene "+name)
    need(not list((SCENE/"sparse/0").glob("*.bin")), "binary override")
    return meta
