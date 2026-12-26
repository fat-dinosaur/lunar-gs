"""R085. Two pinned public orbit aggregates only. No point or edge files, no network."""
from collections import defaultdict
from decimal import Decimal as D, getcontext
from hashlib import sha256
from itertools import product
from pathlib import Path
from io import StringIO
import csv
import sys

getcontext().prec = 40
HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
INPUTS = {
    "E014-C": ("JACKSONPK01", "records/E014/strata.csv",
               "5adf2dc5ec842327c41f1086c3a4581bb104c6d7bdbea502e04abe3552dcc6b5",
               (876, 1216, 1911, 2432, 2954, 3475, 3997, 4518, 5388, 5561, 6431, 7474,
                8169, 10079, 10254, 10949), (4202, 6547)),
    "E022": ("EIMMARTA", "replication/E022/settlement/strata.csv",
             "4c2c8e87f20683be349a25c8e83f4ddcead5fb0e5436094b4f51a16268ce0a98",
             (1168, 1863, 2038, 3081, 4124, 4992, 6730, 7601, 7773, 8296, 8468, 8991, 9686),
             (5648, 8179)),
}
T = "traditional"
FOUR = ("gs", "prior", "stereo", "p_gs")
OTHERS = FOUR+("inverse", "joint", "p_direct", "p_inverse", "plane")
SIX = ("plane", "stereo", "prior", "gs", "inverse", "joint")
KINDS = ("same", "cross")
VIEWS = ("disc", "point")
MASKS = ("common", "fixed", "common6")
CAPS = (1, 5, 20)
EPS = D("1e-9")             # m or unitless, summary consistency only
PAD = EPS*2000              # mm, sensitivity bands on a difference
HALF = D("0.5")
OUT = ("tracks", "conditions", "coverage", "deletions", "blocks", "transfer")


def check(test, message):
    if not test:
        raise AssertionError(message)


def avg(values):
    v = list(values)
    return sum(v, D(0))/len(v)


def band(x, line=0, pad=PAD):
    return 1 if x > line+pad else -1 if x < line-pad else 0


def relation(g, r, loo):
    flags = [band(g, 10), band(r, HALF, EPS), band(loo)]
    return "fail" if -1 in flags else "border" if 0 in flags else "pass"


def load(site):
    name, source, digest, ids, counts = INPUTS[site]
    raw = (EXP/source).read_bytes().replace(b"\r\n", b"\n")
    check(sha256(raw).hexdigest() == digest, "different public strata")
    data = defaultdict(dict)
    for row in csv.DictReader(StringIO(raw.decode("utf8"))):
        fields = ("coverage", "original_mass", "prediction_mass", "available_mass",
                  "mae_m", "rmse_m", "observed1", "observed5", "observed20",
                  "service1", "service5", "service20")
        v = {k: D(row[k]) for k in fields}
        check(all(t.is_finite() and t >= 0 for t in v.values()), "invalid metric")
        for key in ("original", "predicted", "available"):
            v[key] = int(row[key])
        check(v["original"] >= v["predicted"] == v["available"] > 0, "support or reference")
        p = v["coverage"]
        check(0 < p <= 1+EPS and abs(len(ids)*v["original_mass"]-1) < EPS, "orbit normalization")
        check(abs(v["prediction_mass"]-v["available_mass"]) < EPS and
              abs(v["available_mass"]*len(ids)-p) < EPS, "mass")
        last = D(0)
        for c in CAPS:
            y = v["observed"+str(c)]
            check(last-EPS <= y <= min(v["mae_m"], c)*p+EPS, "cap")
            check(abs(v["service"+str(c)]-y-(1-p)*c) < EPS, "fee identity")
            last = y
        key = row["kind"], row["readout"], row["mask"], int(row["orbit"])
        m = row["method"]
        check(m not in data[key], "duplicate")
        data[key][m] = v
    check(set(data) == set(product(KINDS, VIEWS, MASKS, ids)), "inventory")
    for (kind, readout, mask, orbit), panel in data.items():
        check(set(panel) == set(SIX if mask == "common6" else (T, *OTHERS)), "methods")
        for field in ("original", "predicted", "available", "coverage", "available_mass"):
            check(len({m[field] for m in panel.values()}) == 1, "support mismatch")
    for kind, view in product(KINDS, VIEWS):
        main = [data[kind, view, "common", i][T] for i in ids]
        check(sum(v["original"] for v in main) == counts[KINDS.index(kind)], "original count")
        for i, v in zip(ids, main):
            for mask in ("fixed", "common6"):
                p = data[kind, view, mask, i]["gs"]
                check(p["original"] == v["original"] and p["available"] >= v["available"]
                      and p["coverage"]+EPS >= v["coverage"], "nested support")
    return data


def gains(a, b):
    g = [(a["observed"+str(c)]-b["observed"+str(c)])*1000 for c in CAPS]
    for c, delta in zip(CAPS, g):
        check(abs(delta-(a["service"+str(c)]-b["service"+str(c)])*1000) <= PAD, "price")
    return g


def leave(v, j):
    return (sum(v)-v[j])/(len(v)-1)


def supports(panel):
    p = [v["coverage"] for v in panel]
    n = sum(v["original"] for v in panel)
    available = sum(v["available"] for v in panel)
    return dict(tracks=len(p), original=n, available=available, count_fraction=D(available)/n,
                coverage=avg(p), margin_to_half=avg(p)-HALF, tracks_below_half=sum(q < HALF-EPS for q in p),
                min_coverage=min(p), max_coverage=max(p), min_available=min(v["available"] for v in panel),
                min_loo_coverage=min(leave(p, j) for j in range(len(p))),
                loo_below_half=sum(leave(p, j) < HALF-EPS for j in range(len(p))),
                concentration_equivalent=sum(p)**2/sum(q*q for q in p))


def summarize(info, a, b):
    v = [gains(x, y) for x, y in zip(a, b)]
    p = [x["coverage"] for x in a]
    r = avg(p)
    gs = [x[1] for x in v]
    g1, g, g20 = (avg(col) for col in zip(*v))
    raw = avg((x["mae_m"]-y["mae_m"])*1000*q for x, y, q in zip(a, b, p))
    def rmse(col):
        return (avg(x["rmse_m"]**2*q for x, q in zip(col, p))/r).sqrt()
    def payment(col):
        return avg(x["observed5"] for x in col)+(1-r)*5
    loo = [leave(gs, j) for j in range(len(p))]
    check(abs((payment(a)-payment(b))*1000-g) <= PAD, "nominal payment")
    check(all(q > 0 for q in p), "empty track")
    half = (1-r)*5000
    return dict(**info, coverage=r, comparator_paid_m=payment(a), traditional_paid_m=payment(b),
                common_fee_m=(1-r)*5, traditional_cond_raw_m=avg(x["mae_m"]*q for x, q in zip(b, p))/r,
                g1_mm=g1, g5_mm=g, g20_mm=g20, band1_5_mm=g-g1, band5_20_mm=g20-g,
                raw_mass_mm=raw, cond_c5_mm=g/r, cond_equal_track_c5_mm=avg(d/q for d, q in zip(gs, p)),
                cond_raw_mm=raw/r, cond_rmse_mm=(rmse(a)-rmse(b))*1000,
                wins=sum(band(d) > 0 for d in gs), losses=sum(band(d) < 0 for d in gs),
                low_track_mm=min(gs), high_track_mm=max(gs), min_loo_mm=min(loo),
                gate5=relation(g, r, min(loo)), gate1=relation(g1, r, min(leave([x[0] for x in v], j)
                                                                      for j in range(len(p)))),
                potential_lo_mm=g-half, potential_hi_mm=g+half,
                missing_adverse_to_10_mm=(g-10)/(1-r), missing_adverse_to_zero_mm=g/(1-r),
                positive_mass_floor=avg(max(d, 0) for d in gs)/5000,
                negative_mass_floor=avg(max(-d, 0) for d in gs)/5000,
                edge_perturb_radius_mm=max(0, min([(g-10)/(2*r)]+[
                    y/(2*leave(p, j)) for j, y in enumerate(loo)])))


def first_break(values, ids, line, pad, ordered, strict):
    """Smallest number of removals exposing loss of margin. Border kept separate."""
    n = len(ids)
    rank = sorted(range(n), key=lambda i: (-values[i], i))
    for length in range(1, n):
        if ordered:
            groups = [range(i, i+length) for i in range(n-length+1)]
            picked = max(groups, key=lambda g: sum(values[j] for j in g))
        else:
            picked = rank[:length]
        low = (sum(values)-sum(values[j] for j in picked))/(n-length)
        if low < line-pad or (strict and low <= line+pad):
            confirmed = low < line-pad
            label = "|".join(str(ids[j]) for j in sorted(picked))
            return length, label, low, ("below" if confirmed else "border")
    return None, "", None, "none"


def pressure(info, ids, a, b):
    p = [x["coverage"] for x in a]
    v = [gains(x, y)[1] for x, y in zip(a, b)]
    n = len(v)
    tracks = []
    for j, (orbit, x, y) in enumerate(zip(ids, a, b)):
        g1, g, g20 = gains(x, y)
        tracks.append(dict(**info, orbit=orbit, edges=x["original"], available=x["available"],
                      coverage=p[j], comparator_paid_m=x["service5"], traditional_paid_m=y["service5"],
                      g1_mm=g1, g5_mm=g, g20_mm=g20, cond_c5_mm=g/p[j],
                      cond_raw_mm=(x["mae_m"]-y["mae_m"])*1000, signed_part_mm=g/n,
                      loo_g5_mm=leave(v, j), loo_coverage=leave(p, j),
                      zero_service_g5_mm=(sum(v)-g)/n, zero_service_coverage=(sum(p)-p[j])/n))
    blocks = []
    for length in (1, 2, 3):
        for start in range(n-length+1):
            cuts = slice(start, start+length)
            low = (sum(v)-sum(v[cuts]))/(n-length)
            cov = (sum(p)-sum(p[cuts]))/(n-length)
            blocks.append(dict(**info, length=length, start=ids[start], end=ids[start+length-1],
                               remaining_g5_mm=low, coverage=cov, margin10=band(low, 10),
                               margin0=band(low), margin_half=band(cov, HALF, EPS)))
    diagnosis = []
    for order in (True, False):
        record = dict(**info, omission="contiguous" if order else "any")
        for field, seq, line, pad, strict in (("loss10", v, 10, PAD, True),
                                              ("loss0", v, 0, PAD, True),
                                              ("coverage", p, HALF, EPS, False)):
            size, removed, remaining, status = first_break(seq, ids, line, pad, order, strict)
            record.update({field+"_n": size, field+"_tracks": removed,
                           field+"_remainder": remaining, field+"_status": status})
        diagnosis.append(record)
    return tracks, blocks, diagnosis


def run():
    tables = {k: [] for k in OUT}
    primary = {}
    for site, (region, _, _, ids, _) in INPUTS.items():
        data = load(site)
        for kind, readout, mask in product(KINDS, VIEWS, MASKS):
            where = dict(study=site, region=region, kind=kind, readout=readout, mask=mask)
            frame = [data[kind, readout, mask, i] for i in ids]
            tables["coverage"].append(dict(**where, **supports([r["gs"] for r in frame])))
            if mask == "common6":
                continue       # no traditional on the six-method support
            for m in OTHERS:
                a, b = [r[m] for r in frame], [r[T] for r in frame]
                info = dict(**where, comparator=m, four=int(m in FOUR))
                result = summarize(info, a, b)
                tables["conditions"].append(result)
                if (kind, readout, mask) == ("same", "disc", "common"):
                    primary[site, m] = result
                    parts = pressure(info, ids, a, b)
                    for key, part in zip(("tracks", "blocks", "deletions"), parts):
                        tables[key].extend(part)
    for m in OTHERS:
        x, y = [primary[site, m] for site in INPUTS]
        px, py = x["coverage"], y["coverage"]
        dx, dy = x["cond_c5_mm"], y["cond_c5_mm"]
        cov = (py-px)*(dx+dy)/2
        cond = (dy-dx)*(px+py)/2
        total = y["g5_mm"]-x["g5_mm"]
        check(abs(cov+cond-total) < D("1e-29"), "decomposition")
        tables["transfer"].append(dict(comparator=m, four=int(m in FOUR), delta_g5_mm=total,
                                     coverage_term_mm=cov, conditional_term_mm=cond,
                                     delta_cond_c5_mm=dy-dx, jackson_at_eimmart_mass_mm=dx*py,
                                     eimmart_at_jackson_mass_mm=dy*px))
    return tables


def cell(x):
    if isinstance(x, D):
        return format(x, ".10f")
    return x


def encode(rows):
    s = StringIO(newline="")
    writer = csv.DictWriter(s, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: cell(x) for k, x in row.items()})
    return s.getvalue().encode("utf8")


def main():
    check(sys.argv[1:] in ([], ["--record"]), "unknown options")
    for key, records in run().items():
        target = HERE/(key+".csv")
        payload = encode(records)
        if sys.argv[1:]:
            with target.open("xb") as handle:
                handle.write(payload)
        check(target.read_bytes().replace(b"\r\n", b"\n") == payload, "changed "+key)
        print(key, len(records), sha256(payload).hexdigest())


if __name__ == "__main__":
    main()
