"""Post-disclosure E026 only. No stage directories, archives or new sampling."""
import csv
import hashlib
import json
import sys
from bootstrap import ROOT
import numpy as np
from guarded_detail.operators import need, remove, read
from relief_fission import generate
from relief_fission.public import factor
from relief_fission.private import _stream

HERE = ROOT/"06_实验与结果"
E26 = HERE/"replication"/"E026"
sys.path.insert(0,str(HERE/"reviews"/"R105"))
from shape import summarise

REVEAL = "907eb1ddc259f71a559445db615aa366414d14caa1ed25fbcb6d92c9d20d1071"
REGIMES = ("nominal","middle","stress")
FAMILIES = ("smooth","crater","rim","rough")


def cases26():
    raw = (E26/"reveal.json").read_bytes().replace(b"\r\n",b"\n")
    need(hashlib.sha256(raw).hexdigest()==REVEAL,"expected published E026 only")
    doc = json.loads(raw)
    need(doc["id"]=="E026" and len(doc["master"])==64,"reveal")
    seed = bytes.fromhex(doc["master"])
    # Positive square root of the middle covariance along the column axis.
    # Same fixed xi and underlying plane as at the public endpoints.
    i = np.arange(65)
    k = 16*np.eye(65)
    for shift,w in ((1,6.),(2,1.)):
        k += w*(np.roll(np.eye(65),shift,axis=1)+np.roll(np.eye(65),-shift,axis=1))
    e,u = np.linalg.eigh(.5*(np.eye(65)+(2.25*330/201670)*(k@k)))
    mix = (u*np.sqrt(e))@u.T
    axis = 1.5*(i-32)
    for g in range(64):
        ends = generate(seed,g)
        scenes = list(ends)
        for s in ends[::2]:
            family,x = s["family"],s["x"]
            rng = _stream(seed,g,family,"plane")
            z = rng.uniform(-5.,5.)
            east,south = rng.uniform(-.1,.1,2)
            plane = z+east*axis+south*axis[:,None]
            xi = _stream(seed,g,family,"xi").standard_normal((65,65))
            f = factor(xi)
            need(s["regime"]=="nominal" and np.array_equal(s["y"],x+plane+f),"public pair")
            scenes.append(dict(family=family,regime="middle",x=x,y=x+plane+f@mix))
        need({(s["family"],s["regime"]) for s in scenes}==
             {(f,r) for f in FAMILIES for r in REGIMES},"cross")
        yield g,scenes


def table(path):
    with path.open(encoding="ascii",newline="") as f:
        yield from csv.DictReader(f)


def identity26():
    ref = {}
    for part in ("01","02"):
        for r in table(E26/"tables"/("scenes_"+part+".csv")):
            if r["method"] in ("full","no_phase"):
                key = int(r["group"]),r["family"],r["regime"],r["method"]
                need(key not in ref,"duplicate reference")
                ref[key] = r
    weights = {(r["case"],r["method"]):r for r in table(E26/"tables"/"weights_01.csv")
               if r["method"] in ("full","no_phase")}
    need(len(ref)==len(weights)==1536,"disclosed roster")
    def verify(g,scene,method,variant,noise,info,loss,gain,flags):
        if method!="det":
            return
        key = g,scene["family"],scene["regime"],variant
        r = ref.pop(key)
        w = weights.pop((r["case"],variant))
        n = 7 if variant=="no_phase" else 8
        need(w["waves"]=="|".join(map(str,info["waves"])) and
             (n==8 or w["w7"]=="") and noise=="calibrated",("waves",key))
        for label,val in flags.items():
            need(int(r[label])==val,(key,label,r[label],val))
        want = [float(r[k]) for k in ("lo","hi","h","d","gain_h","gain_d","lb_h","lb_d")]
        actual = [*info["interval"],*loss[1],*gain,*info["lb"]]
        want.extend(float(w["w"+str(j)]) for j in range(n))
        actual.extend(info["weights"])
        return float(np.max(np.abs(np.array(want)-actual)))
    return verify


def local_scores(x,values):
    """Post-prediction diagnostics only. Identical proposals share the score."""
    radius = np.arange(-32,33)**2
    mask = radius[:,None]+radius[None,:]<=256
    p = remove(values-x)
    v,h = read(p)
    core = np.stack([(p[:,mask]**2).mean(axis=1),
                     (np.concatenate([v[:,mask[3:-3,1:-1]],h[:,mask[1:-1,3:-3]]],
                                     axis=1)**2).mean(axis=1)],axis=1)
    detail,amplitude,seen = [],[],{}
    for z in values:
        key = z.tobytes()
        if key not in seen:
            seen[key] = summarise(x,z)
        row = seen[key]
        a,b = row["truth_detail_rms_m"],row["aligned_detail_m"]
        detail.append([(b-a)**2,row["detail_rmse_m"]**2])
        amplitude.append(b)
    def wins(z):
        gain = z[0]-z
        return ((gain>=.01*z[0])&(gain>1e-8)).all(axis=1)
    detail = np.array(detail)
    b = np.array(amplitude)
    strict = (detail[:,0]-detail[0,0]>1e-8)&(0<=b)&(b<b[0])&(b[0]<=a)
    return wins(core)[1:],wins(detail)[1:],strict[1:]


def vote(rows):
    groups = list(table(HERE/"records"/"E026"/"trials.csv"))
    need([int(r["group"]) for r in groups]==list(range(64)),"trial order")
    out = {}
    checks = ("useful","central","shape","both")
    for label in dict.fromkeys((r["method"],r["variant"]) for r in rows):
        m,v = label
        subset = [r for r in rows if (r["method"],r["variant"])==label]
        have = [r for r in subset if r["family"]!="smooth" and r["regime"]!="nominal"]
        need(len(have)==384,"eligible")
        counts = {k:[0]*64 for k in checks}
        for r in have:
            for k in checks:
                counts[k][r["group"]] += r[k] if k!="both" else r["central"]*r["shape"]
        score = {}
        for k in checks:
            score[k] = sum(counts[k])
            score["votes" if k=="useful" else k+"_votes"] = sum(n>=2 for n in counts[k])
        score["lossy"] = sum(r["lossy"] for r in have)
        score["counts"] = {k:"".join(map(str,x)) for k,x in counts.items()}
        if m=="det":
            for g,item in enumerate(groups):
                for k in checks[:3]:
                    n = counts[k][g]
                    need(int(item[f"{v}_{k}_count"])==n and int(item[f"{v}_{k}"])==int(n>=2),
                         ("public vote",v,k,g))
                need(int(item[v+"_lossy"])==sum(r["lossy"] for r in have if r["group"]==g),
                     "public attenuation")
                if v=="full":
                    for regime in REGIMES:
                        block = [r for r in subset if r["group"]==g and r["regime"]==regime]
                        fail = any(r["worse"] or r["gap"] for r in block)
                        need(len(block)==4 and fail==bool(int(item[regime+"_failure"])) and
                             any(r["miss"] for r in block)==bool(int(item[regime+"_miss"])),
                             "public failure")
        for k in checks:
            base = out["det/"+v]["counts"][k] if m!="det" else score["counts"][k]
            compare = list(zip(score["counts"][k],base,strict=True))
            score[k+"_added"] = [i for i,(x,y) in enumerate(compare) if x>="2">y]
            score[k+"_lost"] = [i for i,(x,y) in enumerate(compare) if x<"2"<=y]
        out[m+"/"+v] = score
    return out
