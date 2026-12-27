"""Check numerical constants for the north-translation counterexample and repair."""
from fractions import Fraction as F
from pathlib import Path
import json
import runpy

HERE = Path(__file__).resolve().parent
m = runpy.run_path(str(HERE/"verify.py"))
box, S, R, require = (m[n] for n in ("box","S","R","require"))


def check():
    cert = m["check"]()
    require(cert == json.loads((HERE/"independent.json").read_text(encoding="ascii")),
            "independent certificate")
    left, right = m["offset"]
    require(-F(".236")*S < left.lo <= left.hi < -F(".235")*S and
            F(".550")*S < right.lo <= right.hi < F(".551")*S, "offsets")
    require(m["slope"].magnitude() < S*F(".049"), "line slope")
    centres = []
    for row in cert["bands"]:
        centres.append(row["c"])
        if row["other"] == 0:
            centres.append(-row["c"])
        (l0,l1),(r0,r1) = [[F(u) for u in ends] for ends in row["edge_ranges"]]
        require(-2 < l0 <= l1 < 0 < r0 <= r1 < 2, "endpoints")
        require(F(".88") < r0-l1 <= r1-l0 < F("2.62"), "length")
        if row["other"] == 0:
            require(-F(".315") < l0 and r1 < F(".735"), "mirror seed")
    centres.sort()
    sep = min(b-a for a,b in zip(centres, centres[1:]))
    require(sep == 5 and len(centres) == 6, "six side bands")
    # Bound the mirrored old halves, before reflection, in H third coordinates.
    require(34+F(".735")+F(".5")+F(".049")*F(".735") < 36, "seed radius")
    require(36+6*F(".42") < 40, "ground radius")
    require((2*(-box(40).sq()/2048).exp()).lo > S*F(".85"), "height")
    last1 = F(".735")-F(".235")*F("1.70")
    first2 = -F(".315")+F(".550")*F("1.70")
    require(last1 < first2 and 4*F(".551") < F("2.21"), "private old supports")
    cross_gap = sep-2*F("2.21")
    require(cross_gap > 0, "cross-pair separation")
    # Translation in north changes only y. Uniform upper bound on normalized TV.
    a = F(".038") / F(".984")
    lipschitz = (F(".236")+F(".551"))*a*(2+F(".84")*a)
    require(lipschitz < F(".063"), "variable endpoints")
    require((box(".014")*box("2.62")).exp().hi < F("1.04")*S, "tilt")
    tv = F("1.04")*(1+2*F(".063")/F(".88"))
    require(tv < F("1.20"), "TV coefficient")
    # Strict 4 epsilon + 2 log(1+(Gamma-1)*TV) < .044 by log(1+x) <= x.
    perturbed = F(".04") + 2*9*F("1.2")*F(".00018")
    require(perturbed < F(".044"), "illustrative perturbation")
    return dict(band_centres_m=centres, mirror_gap_lower_m=str(first2-last1),
                different_bands_gap_lower_m=str(cross_gap),
                lip_sum_upper=str(lipschitz), tv_coefficient_upper_per_m=str(tv),
                illustrative_error_upper=str(perturbed))


if __name__ == "__main__":
    print(json.dumps(check(), indent=2, sort_keys=True))
