"""Post-hoc E019 diagnostic. Keep both frozen actions; tighten the common-offset bound."""
from pathlib import Path
import sys
import json
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import np, F, HERE, Q, DISK, C, orient, endpoints, infer, ticks, must
from replay import E, S, records, load, LEVELS, generate

SCALE = 504  # exact denominator for 7, 8 and 9


def limits(holes, l, h):
    lo, hi = orient(holes.sign, l, h)
    a1, c1 = endpoints(lo, hi, holes.k)
    p = (holes.a-c1).max(1).astype(np.int64)
    q = (holes.c-a1).min(1).astype(np.int64)
    width = (c1-a1).min(1).astype(np.int64)
    r = np.minimum(32, 4*width)*SCALE
    left = np.maximum(-r, p*8*SCALE//np.where(p >= 0, 7, 9))
    right = np.minimum(r, q*8*SCALE//np.where(q >= 0, 9, 7))
    result = {}
    for idx in np.flatnonzero(left <= right):
        lower, upper = int(left[idx]), int(right[idx])
        must(upper % 8 == 0 and lower % 8 == 0, "fraction encoding")
        high = np.minimum(holes.c[idx]*SCALE, c1[idx]*SCALE+upper-abs(upper)//8)
        low = np.maximum(holes.a[idx]*SCALE, a1[idx]*SCALE+lower+abs(lower)//8)
        must(low <= high, "diamond endpoints")
        for field, d in ((low, lower), (high, upper)):
            offset = field-d
            must((offset >= lo[idx]*SCALE+abs(d)//8) & (offset <= hi[idx]*SCALE-abs(d)//8),
                 "rescan interval")
        key = int(holes.sign[idx]), int(holes.k[idx])
        result[key] = (lower, upper, int(high[DISK[key[1]]].sum()))
    must(bool(result), "empty diamond")
    return result


def ratio(action, caps):
    return min(F(s*int(action[DISK[k]].sum())*SCALE, cap)
               for (s, k), (_, _, cap) in caps.items() if cap)


def examine(w, row):
    # Blind diagnostics, no true height, shift, sign or case in inference/cap construction.
    z, worlds, actions, rho, (_, l, h, _) = infer(w["codes"], w["initial_m"])
    caps = limits(worlds[2], l, h)
    fixed, moved = (ratio(a, caps) for a in (actions[0], actions[-1]))
    b = worlds[-1]
    ratios = b.ratios(actions[-1])
    lattice_impossible = all((b.c[i, DISK[b.k[i]]] % 4 != 0).any()
                             for i, v in ratios.items() if v == rho[-1])
    # Truth audit only after both revised bounds.
    s = -1 if w["level"].endswith("pit") else 1
    k = C.index(tuple(w["metadata"]["center_xy"]))
    delta = w["metadata"]["shifts_128"]
    d = -s*2*(delta[1]-delta[0])*SCALE
    lower, upper, cap = caps[s, k]
    t = ticks(w["truth_m"])-z
    must(lower <= d <= upper and cap >= SCALE*s*int(t[DISK[k]].sum()), "true branch removed")
    for a, old, new, name in ((actions[0], rho[3], fixed, "shift_fixed"),
                              (actions[-1], rho[4], moved, "shift")):
        actual = F(int(a[DISK[k]].sum()), int(t[DISK[k]].sum()))
        must(F(row[name]) == old <= new <= actual, "bad comparison")
    return dict(group=int(row["group"]), case=row["case"], fixed=fixed, moved=moved,
                fixed0=rho[3], moved0=rho[4], off_grid=lattice_impossible)


def run():
    seed = bytes.fromhex(load(E/"reveal.json")["seed_hex"])
    source = {(int(r["group"]), r["level"]): r for r in records(S/"scenes.csv")}
    result = []
    for g in range(64):
        for w in generate(seed, g):
            if w["level"] in LEVELS[:4]:
                result.append(examine(w, source[g, w["level"]]))
        if g % 16 == 15:
            print("public E019 strong", len(result), flush=True)
    must(len(result) == 256, "strong inventory")
    out = {}
    for mode in ("fixed", "moved"):
        gain = {r["case"] for r in result if r[mode] > r[mode+"0"]}
        out[mode] = dict(strict=len(gain), not_strict=[r["case"] for r in result if r["case"] not in gain],
                         new_crossings=[r["case"] for r in result if r[mode+"0"] < Q <= r[mode]],
                         scenes=sum(r[mode] >= Q for r in result),
                         groups=64-len({r["group"] for r in result if r[mode] < Q}))
    out["cannot_attain_on_grid"] = sum(r["off_grid"] for r in result)
    out["unresolved_on_grid"] = [r["case"] for r in result if not r["off_grid"] and r["moved"] == r["moved0"]]
    out["examples"] = {r["case"]: [str(r[k]) for k in ("fixed0", "fixed", "moved0", "moved")]
                       for r in result if r["case"] in ("0021", "0099", "0363")}
    return out


if __name__ == "__main__":
    start = perf_counter()
    text = json.dumps(run(), indent=2, sort_keys=True)+"\n"
    if sys.argv[1:] == ["--record"]:
        with (HERE/"diamond.json").open("x", encoding="utf-8", newline="\n") as file:
            file.write(text)
    must(not sys.argv[1:] or sys.argv[1:] == ["--record"], "unexpected argument")
    must(text == (HERE/"diamond.json").read_text("utf-8"), "changed diamond review")
    print(text, "seconds", round(perf_counter()-start, 2))
