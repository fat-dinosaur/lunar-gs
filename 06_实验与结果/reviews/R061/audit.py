"""Secondary check of the author's exact bytes and a counterexample off the prescribed grid."""
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType

from prove import HERE, S, U, ONE, K, F, times, plus, sub, scale, mag, need


ROOT = HERE.parents[2]
REV = "fb1535ec5b825b4c4ac9d2bd335bdae92331e78f"
R058 = "06_实验与结果/reviews/R058/"
FIXED = "01_基础知识/psf_optimum/fixed.py"


def determinant(u,w):
    matrix = [[sub(K(v-x),K(v+x)) for x in u] for v in w]
    result = (0,0)
    for perm in permutations(range(5)):
        parity = sum(i>j for k,j in enumerate(perm) for i in perm[:k])%2
        term = ONE
        for i,j in enumerate(perm):
            term = times(term,matrix[i][j])
        result = plus(result,scale(term,(-1)**parity))
    return result


def off_grid():
    x = [U//4+j*U//10 for j in range(5)]
    a,b = determinant(x,x)
    c,d = determinant(x,[U+j*U//2 for j in range(5)])
    need(a<=b<0<c<=d,"no sign change")
    def bracket(u,v):
        return [u*10**38//S,-((-v)*10**38//S)]
    return dict(multiplier="1e-38",negative=bracket(a,b),positive=bracket(c,d))


def snapshot():
    out = {}
    for k in [FIXED]+[R058+name for name in ("OBLIQUE.md","DISTANCE.md","extension.py","distance.py",
                                             "extension.json","distance.json","texture.py")]:
        raw = subprocess.check_output(["git","--no-lazy-fetch","--no-replace-objects","cat-file",
                                       "blob",REV+":"+k],cwd=ROOT)
        need(raw==(ROOT/k).read_bytes(),"public source drift "+k)
        out[k] = raw
    return out


def replay(files):
    from oblique import scene,original
    import mpmath as mp
    def run(name):
        return json.loads(subprocess.check_output([sys.executable,"-B","-X","utf8",name+".py"],
                                                   cwd=ROOT/R058))
    manifest = run("distance")
    need(manifest==json.loads(files[R058+"distance.json"]),"distance output")
    shifted = run("extension")["small_steps"]
    baseline = json.loads(files[R058+"extension.json"])["small_steps"]
    errors = []
    for old,new,j in zip(baseline,shifted,(5,7,10,14),strict=True):
        t = mp.mpf(2)**(-j)
        direct = scene(original,t)
        errors.extend(abs(new[k]-y) for k,y in (
            ("budget",direct["amplitude"]),("center_floor",direct["disc_min"]),
            ("continuous_Y",direct["true_min_over_t"][0]*float(t))))
        need(old["t"]==new["t"]==float(t) and
             max(abs(new[k]-old[k]) for k in new)<1.e-11 and
             max(new[k] for k in ("same_field","linear","LS_error"))<1e-10,"extension")
    need(max(errors)<1.e-13,"independent amplitudes")
    return dict(max_direct_diagnostic_difference=max(errors),max_replayed_LS_error=max(
                r["LS_error"] for r in shifted),replayed_intervals=True)


def fixed_check(files):
    # Evaluate K and F at every floating-free input involved in the final certificates.
    fixed = ModuleType("prior")
    exec(compile(files[FIXED],FIXED,"exec"),vars(fixed))
    p = fixed.S
    locations = {p//2}
    knots = []
    for c in json.loads((HERE/"witnesses.json").read_bytes()):
        m = c["m"]
        key = f"{m}/"+("joint" if c["both"] else "model")
        row = json.loads(files[R058+"distance.json"])[key]
        need(c["ii"]==row["active"],"active set")
        r = row["knot_centers_x1e30"]
        knots += [abs(t*U//p-s) for t,s in zip(r,c["t"],strict=True)]
        for j in range(2*m+1):
            x = (2*j+1)*p//4
            locations.add(x)
            for t in r:
                locations.update((t-x,t+x))
    maximum = 0
    for x in locations:
        k,_,f = fixed.basis(x,p)
        for exact,old in ((K(x*U//p),k),(F(x*U//p),f)):
            maximum = max(maximum,mag(sub(exact,scale(ONE,old,p))))
    need(maximum<100*S//p and max(knots)<U//10**17,"basis or switch discrepancy")
    return dict(distinct_arguments=len(locations),max_error_ceiling_units_of_1e30=-((
                -maximum)*p//S),max_switch_difference_units_of_1e44=max(knots))


if __name__=="__main__":
    files = snapshot()
    result = dict(revision=REV,offgrid=off_grid(),basis=fixed_check(files),checks=replay(files),
                  digest={k:sha256(v).hexdigest() for k,v in files.items()})
    print(result["offgrid"],result["basis"],result["checks"])
    path = HERE/"audit.json"
    if path.exists():
        old = json.loads(path.read_bytes())
        need(result["digest"]==old["digest"] and result["basis"]==old["basis"] and
             result["offgrid"]==old["offgrid"],"integer replay changed")
    else:
        with path.open("xb") as f:
            f.write((json.dumps(result,indent=2,sort_keys=True,ensure_ascii=False)+"\n").encode())
