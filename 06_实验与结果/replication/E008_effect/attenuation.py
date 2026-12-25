"""E008, registered support and loss decomposition. No map access here."""
from collections import Counter
from fractions import Fraction
from math import fsum, isclose
from joint_shift import HERE, ROOT, RELEASE, sealed_reference, file_digest, read, require, encode
from population import ORBITS, layout, csv_rows

EVIDENCE = ROOT/"06_实验与结果/reviews/R030/edges.csv"
MEASUREMENT = "486ac2fddc1e6ca7ed7700c2973b470858f3c773816ff1997d32f0736562f116"
AMPLITUDES = "1e10502eeb7329ca8335ce98cfc0b1ecc98666ab333d3ff7eefb42e3f3eb66aa"
ORDER = ("inverse", "stereo", "prior", "joint", "plane")
LAYERS = "ACDTG"


def split(xa, xb, ga, gb, ref, amplitude):
    # x is the comparison, g the GS prediction.
    p, q = xb - xa, gb - ga
    c = abs(ga - xa) + abs(gb - xb)
    d = abs(q - p)
    loss = abs(p - ref) - abs(q - ref)
    t = abs(loss)
    inside = min(p, q) < ref < max(p, q)
    require(t <= d+1e-10 and d <= c+1e-10 and c <= amplitude+1e-8, "triangle inequality")
    # If reference lies between the predictions, the closest margin is lost twice.
    gap = 2*min(abs(p-ref), abs(q-ref)) if inside else 0.
    require(abs(d - t - gap) <= 1.e-10, "open interval identity")
    return dict(A=amplitude, C=c, D=d, T=t, G=loss, inside=inside)


def reduce_terms(group):
    original = sum((e.mass for e, _ in group), Fraction())
    eligible = [(e.mass, t) for e, t in group if t is not None]
    mass = sum((w for w, _ in eligible), Fraction())
    within = [(w, t) for w, t in eligible if t["inside"]]
    mw = sum((w for w, _ in within), Fraction())
    contribution = {k: fsum(float(w)*v[k] for w, v in eligible) for k in LAYERS}
    conditional = {k: x/float(mass) for k,x in contribution.items()} if mass else None
    ratios = {a+"_over_"+b: contribution[a]/contribution[b] if contribution[b] else None
              for a, b in zip("CDTG", "ACDT", strict=True)}
    by_sign = Counter("win" if t["G"] > 0 else "loss" if t["G"] < 0 else "tie" for _, t in eligible)
    return dict(n=len(group), kept=len(eligible), original_weight=str(original), kept_weight=str(mass),
                inside_n=len(within), inside_weight=str(mw), inside_kept_share=float(mw/mass) if mass else None,
                gs={k:by_sign[k] for k in ("win", "loss", "tie")}, contribution_m=contribution,
                conditional_m=conditional, full_m=conditional if original == mass else None,
                ratios=ratios, both_ends_cancel_majority=(2*contribution["D"] < contribution["C"]
                                                       if contribution["C"] else None),
                near_full=(mw*20 <= mass and ratios["T_over_D"] >= .95
                           if ratios["T_over_D"] is not None else None))


def run():
    require(file_digest(EVIDENCE) == AMPLITUDES, "R030 table")
    _, z, y = sealed_reference(MEASUREMENT)
    match = read(RELEASE/"first_summary.json")["edges"]["same"]["common_disc"]
    geom = [e for e in layout()[-1] if e.kind == "same"]
    require(len(geom) == 696, "original edges")
    rows = {m: [] for m in ORDER}
    for e, u in zip(geom, csv_rows(EVIDENCE), strict=True):
        a, b = e.a, e.b
        require((e.orbit, e.site, a, b, e.inv, e.angle) ==
                (u["orbit"], u["site"], u["a"], u["b"], int(u["inv_weight"]), int(u["bin15"])),
                "edge, weight, or order")
        ga, gb = z["gs"][a], z["gs"][b]
        delivered = None not in (ga, gb)
        require(str(delivered) == u["active"], "support mask")
        for m in ORDER:
            xa, xb = z[m][a], z[m][b]
            require(delivered == (None not in (xa, xb)), "method mask")
            term = None
            if delivered and None not in (y[a], y[b]):
                term = split(xa, xb, ga, gb, y[b]-y[a], float(u[m+"_A"]))
                for k in "CD":
                    require(abs(term[k]-float(u[m+"_"+k])) <= 1e-10, "R030 "+k)
            rows[m].append((e, term))
    output = {}
    for m in ORDER:
        groups = {}
        for orbit in ("all", *ORBITS):
            r = reduce_terms([(e,t) for e,t in rows[m] if orbit == "all" or e.orbit == orbit])
            q = match if orbit == "all" else match["by_orbit"][orbit]
            require(r["kept"] == q["evaluated"] and len(rows[m]) == 696 and
                    isclose(r["contribution_m"]["G"], q["retained_contribution_m"][m], abs_tol=1e-12) and
                    isclose(float(Fraction(r["kept_weight"])), q["evaluated_mass"], abs_tol=1e-12),
                    "first summary disagreement")
            groups[orbit] = r
        output[m] = groups
    return dict(study="E008", comparison="control minus GS", meters=True, controls=output,
                source_sha256=AMPLITUDES, release_sha256=MEASUREMENT)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    dest = HERE/"attenuation.json"
    body = encode(run())
    if parser.parse_args().save:
        with dest.open("xb") as f:
            f.write(body)
    require(dest.read_bytes() == body, "decomposition changed")
    print("45 checks against the first release plus edgewise R030", file_digest(dest))
