"""Re-run all 320 single-input predictions in a fresh process, without the controls."""
from develop import (EXP, KEYS, archive, case, make_geometry, np, predict, require)
from report import read


def run():
    data = read()
    refs = archive()
    geometry = make_geometry()
    metrics = {"depth": "depth_m", "score": "score", "loss": "loss", "flat_loss": "flat_loss"}
    diffs = dict.fromkeys(metrics, 0.)
    statuses, same = 0, 0
    for r in data:
        group, k, rot, noise, world = (r[key] for key in KEYS)
        images, sun, view, shape, _ = case(int(group), k, bool(rot), noise, world, refs)
        got = predict(images*EXP, sun, view, shape.w, (shape.cx, shape.cy), geometry)
        for name, key in metrics.items():
            diffs[name] = max(diffs[name], abs(r[name]-got[key]))
        statuses += int((r["status"], r["branches"], r["flat"]) !=
                        (got["status"], ",".join(got["branches"]), got["flat_status"]))
        same += int(got["depth_m"] == r["depth"] and got["score"] == r["score"])
    print("cases", len(data), "max deltas", diffs, "identical depth+score", same,
          "different termination labels", statuses)
    require(np.isfinite(list(diffs.values())).all() and max(diffs.values()) < 1.e-8 and not statuses,
            "numerical or status discrepancy")


if __name__ == "__main__":
    run()
