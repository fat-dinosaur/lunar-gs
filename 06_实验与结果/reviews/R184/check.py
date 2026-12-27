"""Fast consistency checks on the archived summaries and R177 fixed-query certificates."""
from fractions import Fraction as F
import json

from compare import CHECK, c177, rows
from rank import CERT, OUT, need
from physical import exact_checks


def replay_fixed():
    need(__debug__, "R177 requires asserts")
    record = json.loads(CERT.read_text(encoding="ascii"))
    cross = json.loads(CHECK.read_text(encoding="ascii"))
    for i, (phase, test) in enumerate(zip(record["phases"], cross["phases"], strict=True)):
        need(i == phase["phase"] == test["phase"], "phase")
        need(test["candidates"] == phase["count"] == 4125, "count")
        need(test["height_checks"] == phase["count"]*phase["anchors"], "heights")
        need(test["pixels"] == 2*phase["per_view"], "pixels")
        need(phase["uncertain_adjacent"] == 0 and phase["min_adjacent"][0] > 0, "ties")
        need(phase["selected"][0][1] == [0, 0, -2, 0], "winner")
        need(phase["min_rms"] > 3*OUT//1000, "texture")
        margin = F(test["margin_numerator"], test["margin_denominator"])
        need(F(phase["top_gap"][0], OUT) > margin > 0, "margin")
        need(phase["continuous"]["-2"][0] > phase["continuous"]["2"][1], "continuous")
        need(phase["cubic"]["matches"] == [[4, 0, 0, 0]], "cubic")
    for name, computed in (("bounds", c177.certify()), ("cubic", c177.cubic())):
        for raw, row in zip(rows(name), computed, strict=True):
            need(raw.keys() == row.keys() and
                 all(float(raw[k]) == float(v) for k, v in row.items()), name)
            phase = record["phases"][7-row["axis"]]
            if name == "cubic":
                r = phase["cubic"]
                a, b = r["true_gap"]
                need(a <= F(raw["truth_gap"])*OUT <= b, name)
                need(abs(F(raw["q"])-F(r["q_floor"], OUT)) < F("1e-16"), name)
            else:
                if row["quantized"]:
                    scores = {str(k[2]): v for _, k, v in phase["selected"]
                              if k[0] == k[1] == k[3] == 0}
                else:
                    scores = phase["continuous"]
                for d, tag in (("2", "true"), ("-2", "false")):
                    x, y = scores[d][:2]
                    # Restore the actual integer chord endpoints from 17-digit exports.
                    lo, hi = [round(F(raw[tag+s])*c177.D) for s in ("_lo", "_hi")]
                    need(lo*lo*OUT <= 2*(OUT-y)*c177.D**2
                         and 2*(OUT-x)*c177.D**2 <= hi*hi*OUT, (name, tag))
                need(scores["-2"][0]-scores["2"][1] > OUT*F(raw["gap_floor"]),
                     "fixed LS margin")
    print("summary invariants, R177 fixed intervals and cubic tables passed")


if __name__ == "__main__":
    exact_checks()
    replay_fixed()
