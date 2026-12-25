"""Post hoc ablation of the proposal, from the unmodified E011 inputs and intervals."""
from argparse import ArgumentParser
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"E011"))
from contract11 import (N, checked, require, unpack_input, unpack_output, np, resume, sha)
from score11 import verify_worlds, performance, mean, tab, LEVELS
from guarded_gs.inverse import box_bounds
from certified_patch import scan

RESULTS = HERE.parents[1]/"records/E011"
INPUT = "be1e0b62ac0721e40e3d06fd6f0923ad62ea92fd5681c5814d198759ed5bec3f"
SEAL = "cdc5e72961120f3e66917d81281a2f3087f79d8f4e604785a7c3dec517dbd17c"
ORDER = ("guard", "boundary", "minimax", "extended_gs")


def rule(lo, hi, z, proposal):
    # Only for the generated, exactly dyadic E011 bounds and starting heights.
    for r in (lo, hi, z):
        require(np.all(abs(r) <= 4) and np.array_equal(r*256, np.rint(r*256)), "lattice")
    require(np.all(lo <= hi) and np.isfinite(proposal).all(), "invalid")
    b = np.clip(z, lo, hi)
    a, e = np.minimum(z, 2*b-z), np.maximum(z, 2*b-z)
    return dict(guard=np.clip(proposal, np.minimum(z, b), np.maximum(z, b)),
                boundary=b, minimax=np.clip((lo+hi)*.5, a, e),
                extended_gs=np.clip(proposal, a, e))


def exact(arrays):
    """Common exact integer units, no silent overflow or loss of low bits."""
    f = np.asarray(arrays)
    require(np.isfinite(f).all() and np.amax(abs(f)) <= 12, "input range")
    for k in (32, 42, 52, 56):
        a = np.ldexp(f, k)
        if np.array_equal(a, np.rint(a)):
            return a.astype(np.int64)
    # At most two differences of values in [-12,12] are subtracted.
    ratios = [float(x).as_integer_ratio() for x in f.ravel()]
    den = max(b for a, b in ratios)
    return np.array([a*(den//b) for a,b in ratios], dtype=object).reshape(f.shape)


def trials(base, recompute):
    worlds, pins, _ = verify_worlds(base, INPUT, SEAL, "formal", RESULTS/"seed.hex")
    rows = []
    for k,(g,scene,raw,target,boxes,r,shifts,square) in worlds.items():
        codes,z = unpack_input(raw)
        d = unpack_output(checked(base/"package/outputs"/(k+".bin"), pins[k]))
        lo,hi = d["lower"],d["upper"]
        if recompute:
            outer = scan(*box_bounds(codes)[1], shift_m=("1/16", "1/16"))
            require(not outer.empty and np.array_equal(outer.envelope_m(), (lo,hi)), "bounds")
        estimators = rule(lo,hi,z,d["proposal"])
        require(np.array_equal(estimators["guard"], d["guard"]), "baseline")
        t,q,l,u,v,b,m,p = exact([target/64.,z,lo,hi,*estimators.values()])
        require(np.all((l<=t)&(t<=u)), "containment")
        require(np.array_equal(abs(t-v)-abs(t-b),abs(v-b)), "dominance")
        def worst(a):
            return np.maximum(abs(a-l), abs(a-u))
        for a in (v,b,p):
            require(np.all(worst(m)<=worst(a)), "minimax")
        for method, x in zip(ORDER,(v,b,m,p),strict=True):
            require(np.all(abs(t-x)<=abs(t-q)), "harm")
            cross = ((q<t)&(x>t))|((q>t)&(x<t))
            tie = (abs(t-x)==abs(t-q)) & (x!=q)
            win = abs(t-x)<abs(t-b)
            loss = abs(t-x)>abs(t-b)
            extra = dict(cross=int(cross.sum()), moved_tied=int(tie.sum()),
                         beats_bound=int(win.sum()), loses_bound=int(loss.sum()),
                         smaller_worst=int((worst(x)<worst(b)).sum()))
            outcome = performance(estimators[method], z, target, r)
            rows.append(dict(group=g,scene=scene,method=method,**outcome,**extra))
        if recompute and len(rows)%512 == 0:
            print(len(rows)//4, "scenes recomputed", flush=True)
    return rows


def summarize(rows):
    totals,groups = [],[]
    def stats(sub):
        return dict(cells=len(sub)*N*N, **{s:mean([row[s] for row in sub])
                    for s in ("mae_m","mse_m2","depth_error_m")},
                    **{s:sum(row[s] for row in sub) for s in ("changed","harmed","cross",
                       "moved_tied","beats_bound","loses_bound","smaller_worst")},
                    max_harm_m=max(row["max_harm_m"] for row in sub))
    for label,levels in ([(s,[s]) for s in LEVELS]+[("strong",["pit","hill"]),("all",LEVELS)]):
        for method in ORDER:
            sub = [r for r in rows if r["method"]==method and r["scene"] in levels]
            require(len(sub)==64*len(levels), "denominator")
            totals.append(dict(scenes=label,method=method,**stats(sub)))
            if label == "strong":
                for i in range(64):
                    pair = [r for r in sub if r["group"]==i]
                    require(len(pair)==2, "group")
                    groups.append(dict(group=i,method=method,**stats(pair)))
    return totals,groups


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False, description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    records = trials(args.base, args.recompute)
    for table, name in zip(summarize(records), ("summary.csv","pairs.csv"), strict=True):
        data = tab(table)
        if (HERE/name).exists():
            require((HERE/name).read_bytes().replace(b"\r\n", b"\n") == data, "different results")
        print(name, resume(args.base/"boundary"/name,data))
