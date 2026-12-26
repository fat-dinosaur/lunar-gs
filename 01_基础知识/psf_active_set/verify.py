"""Discover or replay the connected graph of analytic optimal branches."""
import argparse
import json
from branches import (S, DIR, LARGE, GROUPS, RAD, label, need, solve, event,
                      validate_anchor, endpoint)
from tube import cell
from barriers import aligned_bound, alternation


def subdivide(m, h, k, a, b, depth=0):
    try:
        cell(m, h, k, a, b)
        return []
    except ArithmeticError:
        if depth >= 10:
            raise
    e = (a[0]+b[0])//2
    seed = [(u+v)//2 for u, v in zip(a[1:], b[1:], strict=True)]
    mid = solve(m, h, k, e, seed=seed)
    return (subdivide(m, h, k, a, mid, depth+1)+[mid]+
            subdivide(m, h, k, mid, b, depth+1))


def search():
    data = {}
    for (m, h), count in GROUPS.items():
        path = [solve(m, h, 0, 0)]
        cuts = []
        for k in range(count+1):
            a = path[-1]
            b = solve(m, h, k, a[0] if k < count else LARGE, k < count, a[1:])
            cuts.append(subdivide(m, h, k, a, b))
            path.append(b)
        data[label(m, h)] = {"anchors": path, "cuts": cuts}
    return data


def run(data):
    alternation()
    same = {m: aligned_bound(m) for m in (4, 8)}
    need(set(data) == {label(m, h) for m, h in GROUPS})
    results = {}
    for (m, h), count in GROUPS.items():
        group = data[label(m, h)]
        path, cuts = group["anchors"], group["cuts"]
        need(len(path) == count+2 and len(cuts) == count+1)
        need(path[0][0] == 0 and path[-1][0] == LARGE)
        need(all(a[0]+2*RAD < b[0] for a, b in zip(path, path[1:])))
        ends = []
        for k, row in ((0, path[0]), (count, path[-1])):
            value = validate_anchor(m, h, k, row)
            need(value-100*RAD > S*34//1000)
            if h:
                u, v = same[m]
                need(value-100*RAD > S*u+v*row[0])
            ends.append(endpoint(value-100*RAD, False))
        events = [event(m, h, k, row) for k, row in enumerate(path[1:-1])]
        parts = []
        for k, sub in enumerate(cuts):
            for row in sub:
                validate_anchor(m, h, k, row)
            seq = [path[k], *sub, path[k+1]]
            audit = [cell(m, h, k, a, b) for a, b in zip(seq, seq[1:])]
            margins = {key: endpoint(min(rec[key] for rec in audit), False, 9) for key in audit[0]}
            if not k:
                margins.pop("released")
            parts.append({"k": k, "cells": len(audit), "lower_bounds": margins})
        results[label(m, h)] = {"end_lower": ends, "switches": events, "branches": parts}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--search", action="store_true")
    args = parser.parse_args()
    roots = search() if args.search else json.loads((DIR/"anchors.json").read_text(encoding="utf-8"))
    report = run(roots)
    print(json.dumps(roots if args.search else report, indent=2))
