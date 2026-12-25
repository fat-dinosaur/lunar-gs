"""Query NAC calibrated metadata only and rank the inward-buffered overlaps."""
import itertools
import json
from pathlib import Path
import re

from shapely import from_wkt
from shapely.geometry import mapping, shape
from shapely.ops import transform, unary_union

from fetch import CACHE, ODE, fetch
from screen import project, score_lines


def nac(name):
    params = dict(query="product", target="moon", ihid="LRO", iid="LROC", pt="CDRNAC4",
                  productid="nac."+name.lower()+"*", results="mf", output="json", limit=4)
    items = json.loads(fetch(name+".json", ODE, params))["ODEResults"]["Products"]["Product"]
    if isinstance(items, dict):
        items = [items]
    found = {}
    for item in items:
        label = item["LabelURL"]
        match = re.fullmatch(name+r"([LR])C\.xml", label.split("/")[-1], re.I)
        if not match:
            raise ValueError("unexpected image identifier")
        side = match[1].upper()
        found[side] = dict(id=name+side+"C", date=item["UTC_start_time"],
                           orbit=item["Start_orbit_number"], label=label,
                           incidence=float(item["Incidence_angle"]),
                           emission=float(item["Emission_angle"]),
                           footprint=item["Footprint_GL_geometry"])
    return found


def classify(site, views):
    def geom(wkt):
        return transform(lambda x, y: project(site, x, y), from_wkt(wkt)).buffer(0)

    choices = []
    for group in views:
        usable = {k: v for k, v in group.items() if 2010 <= int(v["date"][:4]) <= 2014
                  and 0 <= v["incidence"] <= 75}
        opts = [[v] for v in usable.values()]
        if len(usable) == 2:
            opts.append(list(usable.values()))
        choices.append(opts)
    cases = []
    for first, second in itertools.product(*choices):
        fields = [unary_union([geom(p["footprint"]) for p in group]) for group in (first, second)]
        overlap = fields[0].intersection(fields[1]).buffer(-0.3)
        if overlap.is_empty:
            continue
        lines = score_lines(site["tracks"], overlap)
        lengths = [line["km"] for line in lines if line["km"] >= 19.25][:3]
        if not lines:
            continue
        joined = len(first)+len(second) > 2
        priority = (0 if len(lengths) >= 2 and not joined else 1 if len(lengths) >= 2 else
                    2 if lengths else 3)
        items = first+second
        rank = (priority, -len(lengths), -min(lengths or [0.]),
                -sum(lengths), max(p["incidence"] for p in items), site["name"])
        cases.append(dict(name=site["name"], lon=site["lon"], lat=site["lat"],
                          isolation_km=site["isolation_km"], rank=rank,
                          ids=[p["id"] for p in items], joined=joined, views=items,
                          overlap=mapping(overlap), area=overlap.area, lines=lines))
    return cases


def run():
    sites = json.loads((CACHE/"screen.json").read_text())
    visited, selected = [], []
    checked = set()
    for site in sites:
        pair = frozenset([site["image1"], site["image2"]])
        if pair in checked:
            continue
        checked.add(pair)
        if not all(12_000_000 < int(v[2:]) < 180_000_000 for v in pair):
            continue
        try:
            views = [nac(site[k]) for k in ("image1", "image2")]
            cases = classify(site, views)
        except Exception as e:
            print(site["name"], str(e)[:120], flush=True)
            continue
        visited.append(site["name"])
        if cases:
            selected.append(min(cases, key=lambda c: c["rank"]))
        selected.sort(key=lambda c: c["rank"])
        (CACHE/"fine.json").write_text(json.dumps(dict(visited=visited, ranked=selected)))
        if len(visited) >= 24:
            break
    for s in selected[:8]:
        print(s["name"], s["ids"], s["rank"][:2], [round(v["km"], 2) for v in s["lines"][:3]])


if __name__ == "__main__":
    run()
