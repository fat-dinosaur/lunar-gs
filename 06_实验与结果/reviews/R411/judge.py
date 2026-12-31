"""R411. Offline read-only CPU check for the released crop."""
from pathlib import Path
import sys
from itertools import combinations
P = Path(__file__).resolve().parent
A = P.parent/"R410"
sys.path.insert(0, str(P.parent/"R405"))
from lock405 import np, sha, load, read, save, CROP, SRC, FB, DELTA, READY, require, MANIFEST, view_z
from score405 import strong, summary, transition, open_reference, diff

arms = ("base", "freeze", "limit")
seal = "fd412740ccc588d6d4d4efa0a7e6af4273f7490c0e639f2ddad10b9ebbabfb0a"


def audit(root):
    path = root/"R410"
    doc, start = read(A/"predictions.json"), read(A/"start.json")
    require(sha(A/"predictions.json") == sha(path/"predictions.json") == seal and
            sha(A/"start.json") == doc["start"] == sha(path/"start.json"), "seal")
    for f, h in start["scripts"].items():
        require(sha((SRC if f.startswith("stable") else A)/f) == h, f)
    old = P.parent/"R403/ready.json"
    require(start["base"] == sha(old) == READY and len(doc["files"]) == 54, "source")
    for f, h in doc["files"].items():
        require(sha(path/f) == h, f)
    for f, h in start["files"].items():
        key = f if f == "camera.json" else "photo/"+f
        require(doc["files"][f] == h == read(old)["files"][key] == sha(root/"R403"/key), key)
    keys = [f"b{i//3}_{k}" for i,k in enumerate(start["order"])]
    require(doc["order"] == start["order"] and set(keys) == {f"b{i}_{m}" for i in range(2) for m in arms},
            "roles")
    views = {"zero": load(path/"initial_left.npz", ["alpha", "z"])}
    for k in keys:
        r = read(path/k/"complete.json")
        require(r["initial"] == start["files"]["initial_params.npz"] and r["steps"] == 60
                and r["arm"] == k[3:] and r["seed"] == 78, "restart")
        views[k] = load(path/k/"final_left.npz", ["alpha", "z"])
    for v in views.values():
        require(v["z"].shape == (432,2880) and np.array_equal(v["z"] > 0, v["alpha"] > 1e-6), "axis")
    f = root/"R401/native.npz"
    pin = P.parent/"R401/manifest.json"
    require(sha(pin) == MANIFEST and sha(f) == read(pin)["files"]["native.npz"], "old")
    initial = load(f, ["code16","D"])
    c = initial["code16"]
    o = c != -3360
    require(o.sum() == 50836 and np.array_equal(initial["D"][o], c[o]/16+DELTA), "O")
    print("54 files, source, six starts and O passed", flush=True)
    return views, o, FB/initial["D"]


def score(root, views, o, old):
    d = open_reference(root, o)
    z = FB/(d+DELTA)
    acc = o & (abs(old-z) <= 10)
    require(acc.sum() == 31995, "old correct")
    m = dict(all=np.ones_like(o), O=o, H=~o)
    a,b = o[:,:-4],o[:,4:]
    edges = dict(all=np.ones_like(a),OO=a&b, HH=~(a|b), cross=a^b)
    dz = diff(z,"x4")
    output = {}
    for gate in ("half","native"):
        pred = {k:view_z(v["alpha"][CROP],v["z"][CROP],gate) for k,v in views.items()}
        rows = {}
        for k,p in pred.items():
            values = {g:summary(p,z,t,d) for g,t in m.items()}
            values.update({"x4_"+g:summary(diff(p,"x4"),dz,t) for g,t in edges.items()})
            values["old_loss"] = int((acc & ~(abs(p-z)<=10)).sum())
            raw = views[k]["z"][CROP].astype(float)
            ok = views[k]["alpha"][CROP] >= .5 if gate=="half" else raw>0
            win = ok & (abs(raw-733.423523692/(d+209.059)) <= .010)
            for g,t in m.items():
                require((win&t).sum()==values[g]["ok10"], "metre check")
            require((acc & ~win).sum()==values["old_loss"], "legacy")
            rows[k] = values
        pairs = {}
        for i in range(2):
            for l,r in combinations(["zero"]+[f"b{i}_{k}" for k in arms],2):
                pairs[l+">"+r]={g:transition(pred[l],pred[r],z,t) for g,t in m.items()}
                pairs[l+">"+r]["x4"]=transition(diff(pred[l],"x4"),diff(pred[r],"x4"),dz,edges["all"])
        counts = {k:[rows[f"b{i}_{k}"]["H"]["ok10"] for i in range(2)] for k in arms}
        counts["zero"]=[rows["zero"]["H"]["ok10"]]
        output[gate]=dict(rows=rows,pairs=pairs,repeat={k:transition(pred["b0_"+k],pred["b1_"+k],z,~o)
                          for k in arms},wins={k+">"+r:strong(counts[k],v) for k in arms
                          for r,v in counts.items() if k!=r})
    return output


if __name__ == "__main__":
    require(not strong([9,12],[8,8])["win"],"repeat")
    r = summary(np.array([1010.,np.nan]),np.full(2,1000.),np.ones(2,bool))
    require(r["ok10"]==1 and r["cap100"]==55, "missing")
    root = Path(sys.argv[1])
    inputs = audit(root)
    if sys.argv[2:] == ["--score"]:
        out = score(root,*inputs)
        if (P/"result.json").exists():
            require(out == read(P/"result.json"), "replay")
        else:
            save(P/"result.json",out)
        print("score OK")
