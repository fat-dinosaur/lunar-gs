"""Optional offline API smoke test using ONLY named public Git blobs and synthetic strips.

Run separately with -B. No job creation, actual cameras, private inputs or estimation.
"""
import ast
import csv
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import prediction_stage as p

SNAPSHOTS = {
    "04_月球数据/next_orbit/": "56b2a3b28aece16984ee7fff131d4b8a4cc41aa5",
    "05_算法代码/jackson_pair/": "f1bbcf14b7e3659c43415b6e0c51c807708cf903",
    "05_算法代码/jackson_image/": "1255f0685bcee8a8054a730fcb8de5fc5fac4c69",
}
OMITTED = {p.DATA+"next_orbit/runtime.py",
           "05_算法代码/jackson_pair/target.py", p.PROTOCOL}


def source(name):
    if name.startswith(p.CODE):
        return (p.HERE/Path(name).name).read_bytes()
    rev = next((r for prefix, r in SNAPSHOTS.items() if name.startswith(prefix)),
               "ab3f32c52097e7a91d23e224dc45a2706c7adc5c")
    return subprocess.check_output(["git", "--no-lazy-fetch", "--no-replace-objects", "cat-file", "blob",
                                    rev+":"+name], cwd=p.ROOT)


def check(root):
    for name in p.inventory():
        if name in OMITTED:
            continue
        raw = source(name)
        if name.endswith(".py"):
            ast.parse(raw)
        (root/name).parent.mkdir(parents=True, exist_ok=True)
        (root/name).write_bytes(raw)
    seen = p.preview(root)
    p.require(set(seen["missing"]) == OMITTED and seen["prediction"] is None, "unexpected snapshot")
    sources = p.parse((root/"05_算法代码/jackson_pair/sources.json").read_bytes())["sha256_lf"]
    p.require(all(seen["present_sha256"][k] == v for k, v in sources.items()), "solver dependencies")
    assets = p.inputs(root)
    print("named public files", len(seen["present_sha256"]), "of", len(p.inventory()),
          "assets commitment", p.sha(p.encode(assets)))

    def restrict(event, args):
        if event == "subprocess.Popen":
            raise FileNotFoundError("offline import check")
        if event.startswith("socket.") and event != "socket.gethostname":
            raise RuntimeError("no network")
        if event == "open" and isinstance(args[0], (str, bytes)):
            path = Path(os.fsdecode(args[0])).absolute()
            if (path.is_relative_to(p.ROOT/"local") or path.is_relative_to(root/"local")
                    or path.suffix.lower() in {".img", ".lbl", ".xml", ".bsp", ".bc", ".npz"}):
                raise RuntimeError("no private inputs")

    sys.addaudithook(restrict)
    sys.path[:0] = [str(root/key) for key in
                    ("05_算法代码/jackson_stage", "05_算法代码/jackson_image", "05_算法代码", "04_月球数据")]
    del sys.modules["prediction_stage"]
    import prediction_stage as stage
    import contract
    import delivery
    import jackson_pair
    import sensor
    import numpy as np

    p.require(stage.ROOT == sensor.ROOT == contract.ROOT == jackson_pair.ROOT == root
              and stage.PIDS == sensor.PIDS == contract.PIDS == jackson_pair.PIDS
              and stage.SCHEMA == contract.SCHEMA and set(contract.KEYS) == stage.KEYS
              and len(contract.METHODS) == 10 and len(contract.MASKS) == 3
              and stage.encode(assets) == contract.encode(assets), "contract mismatch")
    from next_orbit.support import read_windows
    windows = read_windows()
    with (root/p.DATA/"next_region/centers.csv").open(encoding="utf-8-sig", newline="") as f:
        for win, row in zip(windows.values(), csv.DictReader(f), strict=True):
            p.require(win.site == row["window"] and win.orbit == int(row["orbit"])
                      and abs(float(row["lon_e"])-win.lon_e_deg) < 1.e-9
                      and abs(float(row["lat_n"])-win.lat_n_deg) < 1.e-9
                      and win.stable_64 and win.interpolated == "checked", "window contract")
    print("aligned public geometry rows", len(windows))
    cams = {pid: SimpleNamespace(span=sensor.SCIENCE) for pid in p.PIDS}

    def project(*args):
        return {pid: dict(sample=1000., line=line, inside=True) for pid, line in zip(p.PIDS, [500.5, 702.5])}

    model = SimpleNamespace(rt=SimpleNamespace(PIDS=p.PIDS, project=project), Strip=jackson_pair.Strip)
    site = dict(lon_E=1., lat_N=2.)
    imgs = [np.broadcast_to(np.arange(5064, dtype="<i2")+i, (52224, 5064)) for i in (1, 2)]
    strips = sensor.native(cams, model, site, imgs)
    info = sensor.describe(cams, model, site, strips)
    p.require(info["finite"] == [2000000]*2 and info["actual_line0"] == [300, 502]
              and info["strip_sha256"] == [delivery.identify(x.data) for x in strips], "artificial receipt")
    print("two simulated strips verified", info["actual_line0"])


if __name__ == "__main__":
    p.require(sys.dont_write_bytecode, "run with -B")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    with TemporaryDirectory(dir=p.HERE, prefix="only_public_") as folder:
        check(Path(folder))
