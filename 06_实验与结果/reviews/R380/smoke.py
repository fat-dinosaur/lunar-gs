"""用人工连锁冲突检验真实运行驱动的回放与导出路径。"""
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np

import frozen as f
from synthetic import make

with TemporaryDirectory(dir=f.ROOT/"local") as tmp:
    root = Path(tmp)
    k, base, proposed = make([(20, 120, 0), (23, 110, 3), (26, 100, 3), (29, 90, 3), (50, 130, 3)])
    old = f.rc.views(k, base)
    before = f.shares(old)
    f.c.pack(root/"state.npz", **base)
    f.c.pack(root/"visibility.npz", before=before, after=before)
    f.c.pack(root/"decision.npz", proposed=proposed, delta=np.zeros_like(proposed),
             reason=np.array(["retain"]+["post_occluded"]*3+["cascade"]))
    row, cost = f.experiment(k, base, old, root, root/"demo", "demo")
    f.need([r["fail"] for r in row["rounds"]] == [1, 1, 1, 0], "chain")
    f.need([v["moves"] for v in row["results"].values()] == [0, 1, 1, 1], "choice")
    f.need(cost["renders"] == 7, "render count")
    f.need(f.c.sha(f.HERE/"inputs.json") == f.SHA, "manifest")
    print("OK")
