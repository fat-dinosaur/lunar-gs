"""Post-lock location diagnostic. Compares two existing official readouts only."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import material as m
sys.path.insert(0, str(m.REV/"R333"))
from geometry333 import bands, validity

n = m.count


def compare(a, b, windows):
    valid = [validity(x["z"].astype(float), x["alpha"])[1]["positive"] for x in (a,b)]
    both = valid[0] & valid[1]
    different = (a["z"] != b["z"]) & both
    large = (np.abs(a["z"].astype(float)-b["z"])*1000 > .1) & both
    return {k:dict(n=n(region), both=n(region & both), lost=n(region & ~valid[0] & valid[1]),
                   added=n(region & valid[0] & ~valid[1]), empty=n(region & ~valid[0] & ~valid[1]),
                   changed=n(region & different), above=n(region & large),
                   alpha=n(region & (a["alpha"]!=b["alpha"]))) for k, region in windows.items()}


def census(run, polar=None):
    receipt = m.REC/"E077/predictions.json"
    m.need(m.sha(receipt)==m.sha(run/"predictions.json")==m.SEAL, "seal")
    pins = m.load(receipt)["files"]
    def read(method, start):
        path = method+("/init_view.npz" if start else "/final_view.npz")
        m.need(m.sha(run/path)==pins[path], "input")
        return m.arrays(run/path, ("z","alpha"))
    windows = bands()
    windows["all"] = np.ones_like(windows["pooled"])
    windows["other"] = ~windows["pooled"]
    if polar is not None:
        import score333
        scene = score333.load_scene(polar)
        windows.update(scene.domains(windows["pooled"]))
        m.need(n(windows["tt"])==99156, "global mask")
    result = {}
    for b in range(-1,8):
        for family in m.FAMILIES:
            label = ("" if b<0 else "b"+str(b)+"_")+family
            r = compare(read(label+"_joint", b<0), read(label+"_stable", b<0), windows)
            for k in r["all"]:
                m.need(r["all"][k]==r["pooled"][k]+r["other"][k] and
                       r["pooled"][k]==r["480"][k]+r["672"][k],"partition")
            result[label] = r
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--polar", type=Path)
    parser.add_argument("--save", action="store_true")
    a=parser.parse_args()
    result=census(a.run,a.polar)
    overlap=any(result[f]["pooled"][k] for f in m.FAMILIES for k in ("added","lost","changed","alpha"))
    m.need(overlap==(a.polar is not None),"Use --polar only if the first-stage changes intersect a band")
    m.save(result,"support.json",a.save)
