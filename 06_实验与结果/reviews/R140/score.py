"""R140 deterministic paired audit of E029 A winners. No fit or image evaluation."""
import csv
from collections import defaultdict, Counter
from fractions import Fraction as F
from hashlib import sha256
import io
import json
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from source import HERE, METHODS, WORLDS, LAWS, NOISE, VARIANTS, cells, load, check

T = "transport"
REFS = ("splat", "height")
EPS = F("1e-12")
PROFILES = (("base", "0-7", range(8)), ("base", "1-7", range(1, 8))) + tuple(
    (v, "0-3", range(4)) for v in VARIANTS)
W = ("P", "M", "F", "PMF")


def mean(seq):
    x = list(seq)
    check(bool(x), "empty average")
    return sum(x, F(0))/len(x)


def sign(x):
    return int(x > 0)-int(x < 0)


def counts(seq, prefix):
    tally = Counter(sign(x) for x in seq)
    return {prefix+k: tally[j] for k, j in (("win", 1), ("tie", 0), ("loss", -1))}


def clusters(cases, scores):
    bins = defaultdict(list)
    for c, score in zip(cases, scores, strict=True):
        bins[c.group].append(score)
    check(len(set(map(len, bins.values()))) == 1, "unbalanced")
    return {g: mean(u) for g, u in bins.items()}


def by_factor(cases, fine=False):
    yield "all", cases
    for attr, options in (("law", LAWS), ("rotate", (0, 1)), ("noise", NOISE)):
        for val in options:
            yield f"{attr}={val}", [c for c in cases if getattr(c, attr) == val]
    for law in LAWS:
        for rotate in (0, 1):
            layer = [c for c in cases if c.law == law and c.rotate == rotate]
            yield f"{law}/r{rotate}", layer
            if fine:
                for sigma in NOISE:
                    yield f"{law}/r{rotate}/n{sigma}", [c for c in layer if c.noise == sigma]


def txt(x):
    # Exact round-to-even for summary values. Input depths/photometry are round-tripped.
    if type(x) is F:
        n = round(x*10**15)
        return ("-" if n < 0 else "")+f"{abs(n)//10**15}.{abs(n)%10**15:015d}"
    return "NA" if x is None else x


def make_csv(rows):
    doc = io.StringIO()
    writer = csv.DictWriter(doc, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        check(row.keys() == rows[0].keys(), "column mismatch")
        writer.writerow({k: txt(v) for k, v in row.items()})
    return doc.getvalue().encode("ascii")


def make_json(data):
    return (json.dumps(data, ensure_ascii=True, allow_nan=False, indent=2)+"\n").encode("ascii")


class Audit:
    def __init__(self):
        self.rows, self.true, self.info = load()
        self.tab = defaultdict(list)
        self.err = {key: row.d-self.truth(key[0]) for key, row in self.rows.items()}
        self.abs = {key: abs(v) for key, v in self.err.items()}

    def truth(self, c):
        return self.true[c.group] if c.world == "P" else F(0)

    def describe(self):
        for v, gs, groups in PROFILES:
            for w in W:
                cases = cells(groups, w)
                for m in METHODS:
                    a = [self.rows[c, v, m] for c in cases]
                    diffs = [self.err[c, v, m] for c in cases]
                    errs = list(map(abs, diffs))
                    imax = errs.index(max(errs))
                    mae = mean(errs)
                    row = dict(variant=v, groups=gs, world=w, method=m, n=len(cases),
                               mae=mae, median_abs=median(errs), signed=mean(diffs),
                               negative=sum(d < 0 for d in diffs), positive=sum(d > 0 for d in diffs),
                               max_abs=max(errs), worst=cases[imax].label(), line=a[imax].line,
                               zero_index=sum(t.ix == 8 for t in a) if m != "zero" else None,
                               grid_mae=mean(abs(t.discrete-self.truth(c))
                                             for c, t in zip(cases, a, strict=True)),
                               left=sum(t.ix == 0 for t in a), right=sum(t.ix == 32 for t in a),
                               sse_mean=mean(t.sse for t in a) if m in METHODS[2:] else None,
                               out_rows=sum(t.outside > 0 for t in a) if m in METHODS[2:] else None,
                               out_total=sum(t.outside for t in a) if m in METHODS[2:] else None,
                               normal_max=max(float(t.residual) for t in a) if m in METHODS[2:] else None)
                    self.tab["methods"].append(row)

    def paired(self):
        for v, gs, groups in PROFILES:
            for w in W:
                cc = cells(groups, w)
                for ref in REFS:
                    main = gs == "0-7"
                    for layer, cases in by_factor(cc, fine=main):
                        if gs != "0-7" and layer != "all" and (
                            gs == "1-7" or w == "PMF" or "/" not in layer and
                            not layer.startswith("rotate=")):
                            continue
                        a = [self.abs[c, v, ref] for c in cases]
                        b = [self.abs[c, v, T] for c in cases]
                        gains = [x-y for x, y in zip(a, b, strict=True)]
                        cluster = clusters(cases, gains)
                        check(mean(gains) == mean(cluster.values()), "group weight")
                        row = dict(variant=v, groups=gs, world=w, ref=ref, layer=layer, n=len(cases),
                                   ref_mae=mean(a), t_mae=mean(b), gain=mean(gains),
                                   pair_median=median(gains), group_median=median(cluster.values()),
                                   group_min=min(cluster.values()), group_max=max(cluster.values()),
                                   **counts(gains, "pair_"), **counts(cluster.values(), "group_"))
                        self.tab["effects"].append(row)
                        if layer == "all" and gs != "1-7":
                            for g, score in cluster.items():
                                one = [c for c in cases if c.group == g]
                                drop = mean(val for i, val in cluster.items() if i != g)
                                self.tab["groups"].append(dict(
                                    variant=v, groups=gs, world=w, ref=ref, group=g, n=len(one),
                                    ref_mae=mean(self.abs[c, v, ref] for c in one),
                                    t_mae=mean(self.abs[c, v, T] for c in one), gain=score,
                                    omit_gain=drop, omit_reversal=int(sign(drop)*sign(mean(gains)) < 0)))

    def worlds(self):
        # Intra-triplet residual difference equals depth contrast error.
        for v, gs, groups in PROFILES:
            for m in METHODS:
                for rotate in (None, 0, 1):
                    if gs not in ("0-7",) and rotate is not None:
                        continue
                    cases = [c for c in cells(groups, "P") if rotate is None or c.rotate == rotate]
                    triplets = [{w: self.err[c._replace(world=w), v, m] for w in WORLDS}
                                for c in cases]
                    row = dict(variant=v, groups=gs, rotate="both" if rotate is None else rotate,
                               method=m, n=len(cases))
                    for u, w in ("PM", "PF", "MF"):
                        x = [t[u]-t[w] for t in triplets]
                        row[u+w+"_mae"] = mean(map(abs, x))
                        row[u+w+"_signed"] = mean(x)
                    max3 = [max(map(abs, t.values())) for t in triplets]
                    row["mean_max3"] = mean(max3)
                    row["max3"] = max(max3)
                    row["P_above_both"] = sum(self.true[c.group]+t["P"] > max(t["M"], t["F"])
                                              for c, t in zip(cases, triplets, strict=True))
                    row["P_abs_above_both"] = sum(abs(self.true[c.group]+t["P"]) >
                                                  max(abs(t["M"]), abs(t["F"]))
                                                  for c, t in zip(cases, triplets, strict=True))
                    row["M_deeper_F"] = sum(t["M"] > t["F"] for t in triplets)
                    self.tab["worlds"].append(row)

    def sensitivity(self):
        for v in VARIANTS[1:]:
            for w in WORLDS:
                for m in METHODS:
                    for layer, cases in by_factor(cells(range(4), w)):
                        if layer != "all" and m != T:
                            continue
                        diffs = [self.abs[c, v, m]-self.abs[c, "base", m] for c in cases]
                        step = [abs(self.rows[c, v, m].d-self.rows[c, "base", m].d) for c in cases]
                        group = clusters(cases, diffs)
                        base = mean(self.abs[c, "base", m] for c in cases)
                        new = mean(self.abs[c, v, m] for c in cases)
                        check(mean(group.values()) == new-base, "sensitivity matching")
                        row = dict(variant=v, world=w, method=m, layer=layer, n=len(cases),
                                   base_mae=base, alt_mae=new, cost=new-base,
                                   cost_no0=mean(x for g, x in group.items() if g != 0),
                                   increased=sum(d > 0 for d in diffs),
                                   decreased=sum(d < 0 for d in diffs),
                                   worse_zero=sum(self.abs[c, v, m] > self.truth(c) for c in cases),
                                   mean_abs_move=mean(step), max_abs_move=max(step),
                                   worst_move=cases[step.index(max(step))].label(),
                                   signed=mean(self.err[c, v, m] for c in cases),
                                   max_abs=max(self.abs[c, v, m] for c in cases),
                                   edge=sum(self.rows[c, v, m].edge for c in cases))
                        self.tab["sensitivity"].append(row)

    def sse(self):
        for v, gs, groups in PROFILES:
            for world in W:
                cases = cells(groups, world)
                for ref in REFS:
                    summary = Counter()
                    largest = F(0)
                    for c in cases:
                        left, right = self.rows[c, v, T], self.rows[c, v, ref]
                        check(left.image == right.image, "paired pixels")
                        truth = self.truth(c)
                        ds = right.sse-left.sse
                        dl = right.loss-left.loss
                        dg = abs(right.discrete-truth)-abs(left.discrete-truth)
                        dd = self.abs[c, v, ref]-self.abs[c, v, T]
                        largest = max(largest, abs(ds))
                        # Exact signs for the archived decimal and for binary64 rereading.
                        db = abs(F(float(right.d))-truth)-abs(F(float(left.d))-truth)
                        dsb = F(float(right.sse))-F(float(left.sse))
                        check((sign(ds), sign(dd), ds > EPS) == (sign(dsb), sign(db), dsb > EPS),
                              ("precision-dependent sign", c))
                        stable = ds > EPS and dd < 0
                        summary.update(dict(
                            sse_lower=ds > 0, sse_equal=ds == 0, sse_higher=ds < 0,
                            near_sse=abs(ds) <= EPS, clear_lower=ds > EPS,
                            lower_and_worse=ds > 0 and dd < 0,
                            clear_and_worse=stable,
                            plus_loss_win=stable and dl > EPS,
                            plus_grid_loss=stable and dg < 0,
                            all_four=stable and dl > EPS and dg < 0,
                            same_grid=left.ix == right.ix, grid_better=dg > 0,
                            grid_worse=dg < 0, grid_tie=dg == 0,
                            ref_edge=right.edge, t_edge=left.edge))
                        if gs == "0-7" and len(world) == 1 and stable:
                            self.tab["examples"].append(dict(
                                case=c.label(), ref=ref, t_line=left.line, ref_line=right.line,
                                truth_m=float(truth), t_depth=float(left.d), ref_depth=float(right.d),
                                gain=dd, t_index=left.ix, ref_index=right.ix, grid_gain=dg,
                                t_sse=float(left.sse), ref_sse=float(right.sse),
                                t_loss=float(left.loss), ref_loss=float(right.loss),
                                both_loss=int(dg < 0), all_four=int(dg < 0 and dl > EPS)))
                    self.tab["sse"].append(dict(variant=v, groups=gs, world=world, ref=ref,
                                                n=len(cases), **summary, max_abs_sse=float(largest)))

    def diagnostics(self):
        reused = {}
        for m in METHODS:
            r = [(self.rows[c, "base", m], self.rows[c._replace(rotate=1), "base", m])
                 for c in cells(range(8), "MF") if not c.rotate]
            check(len(r) == 64 and all(a.image == b.image for a, b in r), "flat duplicates")
            reused[m] = dict(changed_depth=sum(a.d != b.d for a, b in r),
                             changed_index=sum(a.ix != b.ix for a, b in r),
                             changed_curve=sum(a.curve != b.curve for a, b in r))
        self.info["base_flat_64_same_image_pairs"] = reused
        all_fit = {k: r for k, r in self.rows.items() if r.sse is not None}
        peak = max(all_fit.values(), key=lambda r: r.residual)
        self.info["all_model_rows"] = len(all_fit)
        self.info["max_normal"] = dict(value=float(peak.residual), line=peak.line)
        self.info["out_nonzero"] = [dict(line=r.line, case=c.label(), variant=v, method=m,
                                        count=r.outside, n=1681)
                                    for (c, v, m), r in all_fit.items() if r.outside]
        self.info["base_edge"] = {
            m: [c.label() for c in cells(range(8)) if self.rows[c, "base", m].edge]
            for m in METHODS if any(self.rows[c, "base", m].edge for c in cells(range(8)))}
        self.info["base_P_grid_changes"] = {
            ref: [c.label() for c in cells(range(8), "P")
                  if self.rows[c, "base", T].ix != self.rows[c, "base", ref].ix]
            for ref in REFS}
        self.info["flat_zero_grid"] = {
            m: sum(self.rows[c, "base", m].ix == 8 for c in cells(range(8), "MF"))
            for m in METHODS[1:]}
        self.info["main_variant"] = "base"
        self.info["sse_screen"] = str(float(EPS))

    def report(self):
        self.describe()
        self.paired()
        self.worlds()
        self.sensitivity()
        self.sse()
        self.diagnostics()
        tables = {name+".csv": make_csv(rows) for name, rows in self.tab.items()}
        self.info["products"] = {k: dict(rows=v.count(b"\n")-1, sha256=sha256(v).hexdigest())
                                 for k, v in tables.items()}
        tables["inputs.json"] = make_json(self.info)
        return tables


def main(args):
    check(args in ([], ["--create"]), "score.py [--create]")
    data = Audit().report()
    if args:
        check(all(not (HERE/k).exists() for k in data), "will not overwrite products")
    for name, raw in data.items():
        if args:
            with (HERE/name).open("xb") as f:
                f.write(raw)
        else:
            check((HERE/name).read_bytes() == raw, "different result: "+name)
        print(name, "created" if args else "matched", len(raw), "bytes")


if __name__ == "__main__":
    main(sys.argv[1:])
