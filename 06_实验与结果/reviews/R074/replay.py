"""Public E019 offline review only. There is no new batch, sample or estimator tuning."""
from pathlib import Path
import csv
import json
import sys
import zlib
from time import perf_counter
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import (np, HERE, ROOT, C, DISK, RING, METRICS, MODES, F, Q, sha256, digest, dif,
                   infer, must, ticks)
from witness import alternative, live, separation
from paired_relief import LEVELS, generate
from paired_batch.public import archive, encode

S = HERE.parent/"R068"
E = ROOT/"06_实验与结果/replication/E019"


def load(path):
    return json.loads(path.read_bytes())


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def pack(pred):
    z, domains, actions, certs, (gaps, low, high, raw) = pred
    # Compare bytes including all branch bounds, constraints, shifts and certificate ratios.
    arrays = [z, *actions, np.array(gaps).reshape(-1, 3), low, high, *raw]
    for b in domains[::2]:
        arrays.extend([b.sign, b.k, b.a, b.c, b.lower, b.upper])
    arrays.append(domains[-1].delta)
    body = [encode([str(q) for q in certs])]
    for a in arrays:
        body += [encode(list(a.shape)), a.astype("<i4").tobytes()]
    return b"".join(body)


def measure(z, v, t, k, rho):
    for change, target in ((v, t), (dif(v), dif(t))):
        must((np.minimum(0, target) <= change) & (change <= np.maximum(0, target)), "overshoot")
        must(abs(target)-abs(target-change) == abs(change), "gain")
    h = (z+v).reshape(33, 33)
    must((abs(h) <= 1024).all() and (abs(np.diff(h, axis=1)) <= 64).all(), "height or slope")

    def disk(a):
        return int(a[DISK[k]].sum())*216-int(a[RING[k]].sum())*13

    must(disk(z) == 0, "initial affine bias")
    recovery = F(disk(z+v), disk(z+t))
    must(0 <= rho <= recovery <= 1, "unsafe ratio")
    contrast = int(abs(dif(v)).sum())
    moved = int(np.count_nonzero(v))
    actual = bool(50*int(abs(v).sum()) >= 1089*256 and moved >= 55 and
                  100*contrast >= 198*256 and recovery >= Q)

    def symmetric(field):
        return abs(dif(field).reshape(-1, 2).sum(axis=1))

    return dict(actual=actual, cert=rho >= Q, joint=actual and rho >= Q, recovery=str(recovery),
                guarantee=str(rho), moved=moved, contrast=contrast,
                sym_worse=int(np.sum(symmetric(t-v) > symmetric(t))))


def test_scene(w, pred, case, official, ref, contacts, alt, bound, group, seed):
    z, domains, actions, rho, (gaps, _, _, _) = pred
    level = w["level"]
    sign = -1 if level.endswith("pit") else 1
    k = C.index(tuple(w["metadata"]["center_xy"]))
    shifts = w["metadata"]["shifts_128"]
    residual = ticks(w["truth_m"])-z
    live(pred, sign, k, residual, shifts)
    out = {m: measure(z, v, residual, k, q) for m, v, q in zip(MODES, actions, rho)}
    initial = out["old"]
    for a, b in zip(("actual", "cert", "joint", "moved", "sym_worse"),
                    ("actual", "certified", "joint", "moved", "sym_worse")):
        must(int(initial[a]) == int(official[b]), "old flag "+b)
    for name, q in (("cert", rho[0]), ("recovery", F(initial["recovery"]))):
        must(q == F(int(official[name+"_num"]), int(official[name+"_den"])), "official "+name)
    if level.startswith("null"):
        must(all(not r["moved"] and F(r["guarantee"]) == 0 for r in out.values()), "null rule")
    new = domains[-1]
    v = actions[-1]
    out["changed"] = bool(np.any(v != actions[0]))
    out["old_signs"] = len(set(domains[0].sign))
    out["new_signs"] = len(set(new.sign))
    if ref is None:
        return out
    must(official["level"] == ref["level"] and int(ref["group"]) == group, "case labels")
    for i, name in enumerate(("box", "holes_fixed", "holes", "shift_fixed", "shift")):
        must(rho[i] == F(ref[name]), case+" score "+name)
    for b, tag in zip(domains[::2], ("branches", "holes_branches", "shift_branches")):
        must(len(b.k) == int(ref[tag]), "branch count "+tag)
    for tag, method in (("holes", "gaps"), ("shift", "new")):
        for key in ("actual", "joint"):
            must(int(out[method][key]) == int(ref[tag+"_"+key]), "R068 test "+key)
    must(digest(actions[0]) == ref["action_sha256"], "action digest")
    old = domains[0]
    ratios = old.ratios(actions[0])
    worst = min(ratios, key=ratios.get)
    reached = old.sign[worst]*old.c[worst]
    must(digest(z+reached) == ref["terrain_sha256"], "old upper digest")
    check = measure(z, actions[0], reached, old.k[worst], rho[0])
    must(F(check["recovery"]) == rho[0], "box not attained")
    separation(pred, contacts)
    # Explicitly count post-propagation extrema which fall back into old holes.
    live_ratios = new.ratios(v)
    scores = [i for i, r in live_ratios.items() if r == rho[-1]]
    hit = lambda i: any(p < new.sign[i]*new.c[i, j] < q for j, p, q in gaps)
    out["worst_gap_hits"] = bool(all(hit(i) for i in scores))
    out["noninteger_caps"] = bool(all(new.c[i, DISK[new.k[i]]].sum() % 4 for i in scores))
    must(F(initial["recovery"]) == F(ref["recovery"]), "R068 recovery")
    if alt is not None:
        h, info = alternative(seed, w, group, alt, sign, k)
        live(pred, sign, k, h, shifts)
        results = {m: measure(z, a, h, k, q) for m, a, q in zip(MODES, actions, rho)}
        before, after = (F(results[key]["recovery"]) for key in ("old", "new"))
        must(before == F(bound["alt"]) < F(initial["recovery"]) and
             after == F(bound["alt_shift_action"]), "alternative ratio")
        for key in ("changed_cells", "changed_noise", "changed_material"):
            must(info[key] == int(bound[key]), "patch count")
        out["alternative"] = dict(info, old=str(before), new=str(after),
                                  old_cert=str(rho[0]), new_cert=str(rho[-1]))
    return out


def summarize(rows):
    strong = [r for r in rows if r["level"] in LEVELS[:4]]
    must(len(strong) == 256, "strong inventory")
    groups = []
    for group in range(64):
        pool = [r for r in strong if r["group"] == group]
        must(len(pool) == 4, "four strong")
        groups.append({m: {f: all(r[m][f] for r in pool) for f in METRICS} for m in MODES})
    totals, transitions = {}, {}
    for tag, samples in (("strong", strong), ("groups", groups)):
        totals[tag] = {m: {f: sum(r[m][f] for r in samples) for f in METRICS} for m in MODES}
        transitions[tag] = {}
        for src, dest in (("old", "gaps"), ("old", "fixed"), ("gaps", "new"),
                          ("old", "new"), ("fixed", "new")):
            tab = {}
            for field in METRICS:
                votes = [int(r[dest][field])-int(r[src][field]) for r in samples]
                tab[field] = [votes.count(1), votes.count(0), votes.count(-1)]
                if tag == "groups" and field == "joint":
                    tab["wins"] = [j for j, q in enumerate(votes) if q > 0]
                    tab["losses"] = [j for j, q in enumerate(votes) if q < 0]
            transitions[tag][src+"->"+dest] = tab
    diagnostics = {}
    for label, samples in (("strong", strong), ("weak", [r for r in rows if r["level"].startswith("weak")]),
                           ("null", [r for r in rows if r["level"].startswith("null")])):
        diagnostics[label] = dict(n=len(samples), changed=sum(r["changed"] for r in samples),
            moved={m: sum(r[m]["moved"] > 0 for r in samples) for m in MODES},
            unprotected_damage={m: sum(r[m]["sym_worse"] for r in samples) for m in MODES},
            less_contrast=sum(r["old"]["contrast"] > r["new"]["contrast"] for r in samples))
    r64 = {r["case"]: r for r in load(HERE.parent/"R064/published.json")["gap"]}
    diffs, changes = Counter(), []
    for r in strong:
        if r["case"] in r64:
            old = F(r64[r["case"]]["offset_cap"])
            new = F(r["fixed"]["guarantee"])
            diffs["R064_higher" if old > new else "equal" if old == new else "R068_higher"] += 1
            if (old >= Q) != (new >= Q):
                changes.append(r["case"])
    must(sum(diffs.values()) == 38, "R064 comparison")
    alternatives = {r["case"]: r["alternative"] for r in strong if "alternative" in r}
    must(len(alternatives) == 22, "incomplete alternatives")
    return dict(totals=totals, wins_ties_losses=transitions, diagnostics=diagnostics,
                comparison_R064=dict(counts=diffs, quarter_status_changes=changes),
                shift_strict=sum(F(r["fixed"]["guarantee"]) > F(r["old"]["guarantee"]) for r in strong),
                new_extreme_gap=sum(r["worst_gap_hits"] for r in strong),
                new_cap_off_lattice=sum(r["noninteger_caps"] for r in strong),
                alternatives=alternatives)


def run():
    src = load(E/"reveal.json")
    seed = bytes.fromhex(src["seed_hex"])
    must(sha256(seed).hexdigest() == load(E/"commitment.json")["master_sha256"], "source pin")
    manifest = load(E/"receipts/manifest.json")
    must(sha256((E/"receipts/trials.csv").read_bytes()).hexdigest() == manifest["files"]["trials.csv"],
         "trial digest")
    records0 = {(int(r["group"]), r["level"]): r for r in records(E/"receipts/trials.csv")
                if r["method"] == "soft"}
    ref = {r["case"]: r for r in records(S/"scenes.csv")}
    limits = {r["case"]: r for r in records(S/"bounds.csv")}
    contacts, alt = load(S/"contacts.json"), load(S/"alternatives.json")
    must(len(records0) == 512 and len(ref) == 256 and len(contacts) == 11, "source inventory")
    inputs, outputs = {}, {}
    seen, rows = {}, []
    for group in range(64):
        for w in generate(seed, group):
            img, z = w["codes"], w["initial_m"]
            raw = archive(codes=img, initial_m=z)
            pred = infer(img, z)
            body = pack(pred)
            must(raw == archive(codes=img, initial_m=z), "changed inputs")
            if raw in seen:
                must(body == zlib.decompress(seen[raw]), "unequal predictions for identical input")
            else:
                seen[raw] = zlib.compress(body, level=1)
            level = w["level"]
            row = records0[group, level]
            case = row["case"]
            inputs[case] = sha256(raw).hexdigest()
            outputs[case] = sha256(body).hexdigest()
            result = test_scene(w, pred, case, row, ref.get(case), contacts.get(case, []),
                                alt.get(case), limits.get(case), group, seed)
            rows.append(dict(result, case=case, group=group, level=level))
        if group % 8 == 7:
            print("E019 public", len(rows), flush=True)
    must(len(inputs) == 512 and sha256(encode(inputs)).hexdigest() == load(E/"input.json")["images"],
         "image pins")
    must(set(contacts) == {r["case"] for r in rows if r["level"] in LEVELS[:4] and
                           r["old"]["guarantee"] == r["fixed"]["guarantee"]}, "uncovered tie")
    for digest in set(inputs.values()):
        ids = [key for key, val in inputs.items() if val == digest]
        must(len({outputs[key] for key in ids}) == 1, "duplicate disagreement")
    report = summarize(rows)
    report.update(unique_inputs=len(set(inputs.values())), archive_sha256=sha256(encode(outputs)).hexdigest())
    return report


if __name__ == "__main__":
    start = perf_counter()
    text = json.dumps(run(), indent=2, sort_keys=True)+"\n"
    if sys.argv[1:] == ["--record"]:
        with (HERE/"review.json").open("x", encoding="utf-8", newline="\n") as file:
            file.write(text)
    must(not sys.argv[1:] or sys.argv[1:] == ["--record"], "unexpected argument")
    must(text == (HERE/"review.json").read_text("utf-8"), "changed review")
    print("review OK", round(perf_counter()-start, 2), "seconds", flush=True)
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes as wt

        class Counters(ctypes.Structure):
            _fields_ = [("size", wt.DWORD), ("faults", wt.DWORD), ("peak", ctypes.c_size_t),
                        ("other", ctypes.c_size_t*7)]

        api = ctypes.WinDLL("kernel32")
        api.GetCurrentProcess.restype = wt.HANDLE
        m = Counters()
        m.size = ctypes.sizeof(m)
        read = ctypes.WinDLL("psapi").GetProcessMemoryInfo
        read.argtypes = (wt.HANDLE, ctypes.POINTER(Counters), wt.DWORD)
        must(read(api.GetCurrentProcess(), ctypes.byref(m), m.size), "working set query")
        print("peak working set", m.peak, "bytes")
        must(m.peak <= 800_000_000, "memory budget")
