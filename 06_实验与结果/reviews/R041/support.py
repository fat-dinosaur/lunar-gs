"""Keep original weight exactly. A lost pair may have only one lost endpoint."""
from collections import Counter, defaultdict
from fractions import Fraction

from identity import check

STATES = ("refused", "fixed_missing", "lost_at_six", "lost_at_ten", "full_ten")
KINDS = {"same": "edges", "cross": "cross"}


def indicators(station, flags):
    keys = station["position"]["point_keys"]
    masks = {"all": set(keys), **flags}
    check(masks["common"] <= masks["common6"] <= masks["fixed"] <= masks["all"],
          "support outside original")
    for r in ("3", "6"):
        check(masks["box"+r] <= masks["circle"+r] <= masks["common"] and
              masks["box"+r] <= masks["nodes"+r] <= masks["common"], "pressure support")
    check(all(masks[t+"6"] <= masks[t+"3"] for t in ("circle", "box", "nodes")), "pressure nesting")
    beams = {k: [key in subset for key in keys] for k, subset in masks.items()}
    result = {"beams": beams}
    for kind, table in KINDS.items():
        result[kind] = {k: [a["key_a"] in subset and a["key_b"] in subset for a in station[table]]
                        for k, subset in masks.items()}
    for v in result.values():
        v["lost_6_to_10"] = [a and not b for a, b in zip(v["common6"], v["common"], strict=True)]
    return result


class Ledger:
    def __init__(self):
        self.orbits = defaultdict(Counter)
        self.global_counts = Counter()

    def add(self, station, flags, *, mapped=True):
        p = station["position"]
        group = self.orbits[p["orbit"]]
        stats = indicators(station, flags)
        tally = Counter()
        for domain in stats["beams"]:
            tally[domain, "beams"] = sum(stats["beams"][domain])
            for kind, table in KINDS.items():
                valid = stats[kind][domain]
                tally[domain, kind] = sum(valid)
                tally[domain, kind+"_mass"] = sum((Fraction(1, edge["inv_weight"])
                    for edge, yes in zip(station[table], valid, strict=True) if yes), Fraction(0))
        for name, subsets in stats.items():
            # Classify pairs directly. Two endpoint failures can be at different levels.
            check(mapped or not any(subsets["fixed"]), "refusal with nominal support")
            for i, (fixed, six, ten) in enumerate(zip(subsets["fixed"], subsets["common6"],
                                                       subsets["common"], strict=True)):
                state = (0 if not mapped else 1 if not fixed else 2 if not six else 3 if not ten else 4)
                tally[STATES[state], name] += 1
                if name != "beams":
                    inv = station[KINDS[name]][i]["inv_weight"]
                    tally[STATES[state], name+"_mass"] += Fraction(1, inv)
        group.update(tally)
        self.global_counts.update(tally)
        # Bit j follows the frozen local point order, including refused windows.
        return {k: "".join("1" if flag else "0" for flag in v) for k, v in stats["beams"].items()}

    def finish(self):
        def partition(counts):
            def column(name):
                return {k: counts[k, name] for k in STATES}
            for field in ("beams", "same", "cross", "same_mass", "cross_mass"):
                check(sum(column(field).values()) == counts["all", field] and
                      counts["lost_at_ten", field] == counts["lost_6_to_10", field] and
                      counts["full_ten", field] == counts["common", field], "D5 partition")
            row = dict(spots=column("beams"), same=column("same"), cross=column("cross"))
            for kind in KINDS:
                weights = column(kind+"_mass")
                row[kind+"_original_weight"] = {k: float(v) for k, v in weights.items()}
                row[kind+"_exact"] = {k: str(v) for k, v in weights.items()}
            return row

        def normalize(counts, target):
            out = {}
            for k in KINDS:
                check(counts["all", k+"_mass"] == target, "original mass "+k)
            for field in ("beams", "same", "cross", "same_mass", "cross_mass"):
                check(counts["common6", field] == counts["common", field]+counts["lost_6_to_10", field],
                      "support transfer")
            for (domain, field), value in counts.items():
                if domain in STATES:
                    continue
                row = out.setdefault(domain, {})
                if isinstance(value, Fraction):
                    row[field] = float(value)
                    row[field+"_exact"] = str(value)
                else:
                    row[field] = value
            return out
        return dict(all_tracks=partition(self.global_counts),
                    by_track={str(k): partition(v) for k, v in sorted(self.orbits.items())},
                    overall=normalize(self.global_counts, 1),
                    by_orbit={str(k): normalize(v, Fraction(1, len(self.orbits)))
                              for k, v in self.orbits.items()})
