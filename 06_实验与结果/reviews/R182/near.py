"""R182. Near winners using only best h for each shape. All distance tests in ticks."""
from itertools import product, combinations
from decimal import Decimal
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from review import WIDTHS, MAPS, MODELS, K, emit, load, check, surface

LIMITS = ("0.000","0.001","0.005","0.010","0.020")
POOLS = dict(**MODELS,U=range(225))


def clique(adjacency):
    """Exact maximum, with an independent-set coloring bound on every prefix."""
    best = []

    def visit(chosen, remaining):
        nonlocal best
        if len(chosen)>len(best):
            best = chosen
        if len(chosen)+remaining.bit_count()<=len(best):
            return
        order = []
        left = remaining
        color = 0
        while left:
            color += 1
            available = left
            while available:
                bit = available & -available
                v = bit.bit_length()-1
                order.append((v,color))
                left ^= bit
                available &= ~(bit | adjacency[v])
        for v,bound in reversed(order):
            if len(chosen)+bound<=len(best):
                break
            visit(chosen+[v], remaining & adjacency[v])
            remaining ^= 1<<v

    visit([], (1<<len(adjacency))-1)
    check(all(adjacency[i] & (1<<j) for i,j in combinations(best,2)),"non-clique")
    return sorted(best)


def diameter(a,b):
    delta = [x-y for x,y in zip(a,b,strict=True)]
    lo,hi = min(delta),max(delta)
    return max(hi,-lo),hi-lo


def conflicts(z):
    adj = [[0]*len(z) for _ in range(2)]
    extreme = [(0,0,0)]*2
    for i,j in combinations(range(len(z)),2):
        for u,(val,limit) in enumerate(zip(diameter(z[i],z[j]),(32,64),strict=True)):
            if val>extreme[u][0]:
                extreme[u] = (val,i,j)
            if val>limit:
                adj[u][i] |= 1<<j
                adj[u][j] |= 1<<i
    return adj,extreme


def options(peaks,ids):
    # The published decimal scores define the closed inequalities.
    ordered = sorted((i for i in ids if peaks[i]),key=lambda i:-peaks[i][2])
    check(ordered,"empty family")
    scores = {i:Decimal(str(peaks[i][2])) for i in ordered}
    lead = scores[ordered[0]]
    for tol in LIMITS:
        yield tol, [i for i in ordered if lead-scores[i]<=Decimal(tol)]


def study(data):
    rows,examples = [],[]
    for (w,k),p in data.items():
        for m,tag in product(range(8),(1,2)):
            peaks = [q["peak"][m][tag] for q in p["profiles"]]
            z = {i:surface(i,a[0]) for i,a in enumerate(peaks) if a}
            for f,ids in POOLS.items():
                for tol,chosen in options(peaks,ids):
                    key = dict(width=w,k=k,code=MAPS[m],train=7 if tag==1 else 6,family=f,gap=tol)
                    adj,extremes = conflicts([z[i] for i in chosen])
                    row = dict(**key,n=len(chosen),winner=chosen[0])
                    example = dict(**key)
                    for side,(graph,(span,i,j),scale) in enumerate(zip(adj,extremes,(8,16),strict=True)):
                        pre = "free_" if side else ""
                        ix = clique(graph)
                        row[pre+"pairs"] = sum(v.bit_count() for v in graph)//2
                        row[pre+"against"] = graph[0].bit_count()
                        row[pre+"diam_m"] = span/scale
                        row[pre+"clique"] = len(ix)
                        example[pre+"ids"] = " ".join(str(chosen[v]) for v in ix)
                        example[pre+"span_i"] = chosen[i]
                        example[pre+"span_j"] = chosen[j]
                        a = graph[0]
                        example[pre+"rival"] = chosen[(a & -a).bit_length()-1] if a else None
                    check(row["free_pairs"]<=row["pairs"] and row["free_clique"]<=row["clique"]
                          and row["free_against"]<=row["against"],"non-nested")
                    rows.append(row)
                    if m==0:
                        examples.append(example)
    return rows,examples


def summarize(rows):
    result = {}
    for w,f,tol in product(WIDTHS,POOLS,LIMITS):
        z = [r for r in rows if (r["width"],r["code"],r["family"],r["gap"])==(w,"I",f,tol)]
        check(len(z)==30,"denominator")
        summary = dict(total=sum(r["n"] for r in z),median=median(r["n"] for r in z),
                       maximum=max(r["n"] for r in z),possible_pairs=sum(r["n"]*(r["n"]-1)//2 for r in z))
        for pre in ("","free_"):
            ks = [r["k"] for r in z if r[pre+"pairs"]>0]
            summary.update({pre+"cases":len(ks),pre+"windows":len(set(ks)),
                            pre+"both_phases":len(ks)-len(set(ks)),
                            pre+"clique_max":max(r[pre+"clique"] for r in z),
                            pre+"diam_max_m":max(r[pre+"diam_m"] for r in z),
                            pre+"against":sum(r[pre+"against"] for r in z),
                            pre+"pairs":sum(r[pre+"pairs"] for r in z)})
        result[f"{w}_{f}_{tol}"] = summary
    return result


if __name__=="__main__":
    rows,examples = study(load())
    emit({"near.csv":rows,"examples.csv":examples,"summary.json":summarize(rows)})
