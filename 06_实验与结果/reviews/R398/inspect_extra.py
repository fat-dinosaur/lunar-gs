"""Read frozen tables. Compare the two pairs separately."""
from pathlib import Path
import runpy

helpers = runpy.run_path(str(Path(__file__).with_name("report.py")))
load, query, avg = (helpers[k] for k in ("load", "query", "avg"))


def main():
    table = load("extra")
    pairs = load("extra_pairs")
    metrics = load("actions")
    arms = list(dict.fromkeys(r["arm"] for r in table))
    def region(arm, tag, case="TOTAL"):
        return query(table, case=case, arm=arm, region=tag)
    def joint(arm, tag, case):
        return query(pairs, case=case, arm=arm, region=tag)
    def value(r):
        return (int(r["mm10"]), avg(r))
    print("H 10mm by T1 T2 T3 T4, old lost; T1/T2 rescue, T3/T4 shared 1px")
    for arm in arms:
        m = query(metrics, case="TOTAL", arm=arm)
        print(arm, *(int(region(arm, "H", k)["mm10"]) for k in ("T1", "T2", "T3", "T4")),
              int(m["lost_old"]), *(int(joint(arm, "challenge", k)["px1"]) for k in ("T1", "T2")),
              *(int(joint(arm, "joint", k)["px1"]) for k in ("T3", "T4")))
    for tag in ("challenge", "void", "wrong", "correct"):
        print(tag, int(joint("classic", tag, "T1")["n"]))
    for tag in ("front", "joint", "joint_hole", "exclusive"):
        print(tag, *(int(joint("classic", tag, k)["n"]) for k in ("T3", "T4")))
    for tag in ("H", "O_good", "free", "take_a", "take_b", "bridge", "integer",
                "flip", "failed_free", "steep", "level", "take_b_steep", "take_b_flat",
                "bridge_steep", "bridge_flat"):
        count = int(region("classic", tag)["n"])
        print(tag, count, *(value(region(arm, tag))
                            for arm in ("classic", "carve", "wide", "bridge")))
    for a in ("branch_a", "carve", "bridge", "bridge_round", "bridge_plane", "wide"):
        row = query(metrics, case="TOTAL", arm=a)
        print(a, "changed gained lost off-fail/n hidden change",
              *(int(row[k]) for k in ("changed", "helped", "hurt", "off_fail", "off_n",
                                      "hidden_change")))
    for a in ("classic", "branch_a", "carve", "b_zero", "b_linear", "b_open", "bridge",
              "bridge_zero", "bridge_linear", "bridge_plane", "bridge_screen", "bridge_round"):
        print(a, "take_b, bridge, occluded",
              *(value(region(a, r)) for r in ("take_b", "bridge", "occluded")))


if __name__ == "__main__":
    main()
