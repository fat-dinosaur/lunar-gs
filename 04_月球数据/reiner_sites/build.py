"""Enumerate the E013 pool and reproduce the frozen no-go decision, not a sample."""
import argparse
from itertools import combinations
import math
from geometry import load, need, write, offsets, pairs
from select_sites import choose, compatible, stratify, windows


def cover(ordered):
    """Each band spans less than 180 m north. Leaders have at least 180 m separation."""
    bands = []
    for v in ordered:
        if not bands or v.north - bands[-1][0].north >= 180:
            bands.append([])
        bands[-1].append(v)
    return bands


def certificate(choices):
    combined = sorted(choices[6677] + choices[9805], key=lambda v:(v.north, v.orbit, v.first, v.length))
    bands = cover(combined)
    proof = []
    diameters = []
    for j, group in enumerate(bands, 1):
        east_span = max(v.east for v in group)-min(v.east for v in group)
        north_span = group[-1].north-group[0].north
        plane_diam = max((math.hypot(a.east-b.east, a.north-b.north)
                          for a,b in combinations(group, 2)), default=0.)
        sphere_diam = max((math.hypot(*offsets(a.lon,a.lat,b.lon,b.lat))
                           for a,b in combinations(group, 2)), default=0.)
        need(max(plane_diam, sphere_diam, north_span, east_span)<180, "not a conflict clique")
        diameters.append((plane_diam, sphere_diam))
        proof.append(dict(group=j,windows=len(group),north_first_m=f"{group[0].north:.6f}",
                          north_span_m=f"{north_span:.6f}",east_span_m=f"{east_span:.6f}",
                          plane_diameter_m=f"{plane_diam:.6f}",sphere_diameter_m=f"{sphere_diam:.6f}",
                          window_keys="|".join(v.key for v in group)))
    step = min(b[0].north-a[0].north for a,b in zip(bands,bands[1:]))
    need(step>=180 and len(bands)<24, "obstruction not reproduced")
    return proof, dict(orbits=[6677,9805],windows=len(combined),required_minimum=24,
                       packing_maximum_without_quotas_or_strata=len(bands),
                       max_group_diameter_m=round(max(x for x,y in diameters),6),
                       max_group_geodesic_m=round(max(y for x,y in diameters),6),
                       minimum_leader_north_step_m=round(step,6))


def build(data):
    choices = windows(data)
    order = sorted(choices, key=lambda o:(len(choices[o]),o))
    need(order[:2]==[6677,9805], "priority changed")
    try:
        choose(choices)
    except ValueError as exc:
        need(str(exc)=="orbit 9805: cannot achieve 12 strata", "different rejection")
    else:
        raise ArithmeticError("unexpected success")
    first = stratify(choices[6677], [])
    left = [v for v in choices[9805] if all(compatible(v,a) for a in first)]
    proof, bounds = certificate(choices)
    candidates, coverage = [], []
    for o in order:
        track, allsites = data[o], choices[o]
        coverage.append(dict(orbit=o,frames=len(track),spots=sum(len(f.pts) for f in track.values()),
                             frames_with_pair=sum(bool(list(pairs(f.pts))) for f in track.values()),
                             windows=len(allsites),multi_windows=sum(v.merit[0]>0 for v in allsites),
                             loop_windows=sum(v.merit[1]>0 for v in allsites),
                             max_north_only=len(cover(allsites))))
        for v in allsites:
            candidates.append(dict(orbit=o,first_record=v.first,frames=v.length,shift_e_m=v.move))
    summary = dict(trial="E013",selection_protocol="ab19333",decision="infeasible",
                   authorized_for_rdr=False,centers=0,frames=0,spots=0,edges=0,
                   candidate_windows=len(candidates),order=order,
                   failed_prefix=dict(provisional_6677=len(first),remaining_9805=len(left),
                                      north_only_upper_9805=len(cover(left))),
                   certificate=bounds)
    return {"candidates.csv":candidates,"coverage.csv":coverage,"certificate.csv":proof,
            "summary.json":summary}


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--create",action="store_true")
    args = parser.parse_args()
    for name,rows in build(load()).items():
        write(name,rows,args.create)
    print("E013 INFEASIBLE - 0 nominated, no RDR windows")
