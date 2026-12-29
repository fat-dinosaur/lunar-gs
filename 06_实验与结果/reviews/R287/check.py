"""R287 cross-check of public records. Does not require any input photos."""
import csv
import json
from math import hypot, pi
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(file):
    return json.loads((HERE/file).read_text(encoding="utf-8"))


def need(condition, label):
    if not condition:
        raise ArithmeticError(label)


def main():
    main = read("images.json")
    sparse = read("sparse/summary.json")["observed"]
    phase = read("secondary.json")
    sensitivity = read("sensitivity.json")
    synth = read("synthetic.json")
    need(2*pi*.4*(256/19+128/23) < 48, "counterexample")
    need(all(r["different_dn"] == 0 for r in synth["four_images"]), "image ambiguity")
    need(all(r["moving_as_small"] == 108 for r in synth["rows"] if
             r["pattern"] == "sensor" and hypot(*r["imposed"]) > 1), "hidden shifts")
    need(sensitivity["synthetic_fixed_bar"]["accepted"], "highlight counterexample")
    with (HERE/"cells.csv").open(encoding="utf-8") as f:
        ledger = list(csv.DictReader(f))
    need(len(ledger) == 12*414, "denominator")
    total = [0]*5
    for pair, data in main["results"].items():
        real = pair[0] == pair[1]
        need(data["joint"]["signal"] == ("small" if real else "thin"), pair)
        for eye in ("left", "right"):
            key = pair+"_"+eye
            rows = [r for r in ledger if r["pair"] == pair and r["eye"] == eye]
            xy = {(int(r["x"]), int(r["y"])) for r in rows if int(r["accepted"])}
            a, b = data[eye], phase[key]
            g = b["groups"]["grid"]
            need(len(rows) == a["cells"] == a["complete"] == g["total"] == 414, "input supports")
            need(len(xy) == a["count"] == g["repeatable"], "accepts")
            need(sum(x[0] for x in a["photo"].values()) == len(xy), "exposure")
            if not real:
                need(not xy and not b["joint_xy"], "cross-station")
                continue
            ref = sparse[pair[0]+"_"+eye]
            need(ref["input_sha256"] == [main["hashes"][f"{pair[0]}_{ang}.npz"] for ang in (30, 270)],
                 "input agreement")
            need(ref["T"]["support"] == ref["full"]["support"] == 1, "sparse abstention")
            t = sensitivity["results"][key]
            need([[r["x"], r["y"]] for r in t["trials"]] == b["joint_xy"], "probe membership")
            need(len(b["joint_xy"]) == g["joint"], "phase")
            for row in t["trials"]:
                need((row["x"], row["y"]) in xy, "eligibility")
                need(row["passed"] == (all(row["retain"]) and all(v <= .25 for v in row["error"])), "gate")
            if eye == "left":
                need(sum(b["groups"][s]["total"] for s in ("terrain", "background", "remainder")) == 414,
                     "terrain denominator")
                need(b["groups"]["inner"]["joint"] == sum(r["terrain27"] for r in t["trials"]), "inner")
            total = [u+v for u, v in zip(total, [len(xy), a["tail_gt1"], g["joint"],
                                                 sum(r["passed"] for r in t["trials"]),
                                                 sum(r["passed"] and r.get("terrain31", False)
                                                     for r in t["trials"])], strict=True)]
    need(total == [439, 58, 121, 87, 32], "reported counts")
    print("OK: direction, >1 px, two methods, perturbations, left terrain:", *total)


if __name__ == "__main__":
    main()
