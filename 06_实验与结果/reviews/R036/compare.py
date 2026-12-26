"""Read-only comparison performed after R036's independent result commit.

The original PC01 Python files are hashed as bytes only. No imports from PC01.
"""
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

from audit import (A, B, C, D, HALF, H, I, L, M, N, Q, R, T, Z, allowed, bands, dot,
                   has, improvements, mul, plus, relaxation, rho, slope, sweep, w)

ROOT = Path(__file__).resolve().parents[3]/"01_基础知识"/"planar_certificate"


def read(name):
    return (ROOT/name).read_bytes().replace(b"\r\n", b"\n")


def scores(row):
    if row["verdict"] == "excluded":
        minimum = Q(row["upper"])
    else:
        minimum = -H
    for name, step in (("short", Q('.4')), ("long", Q('.92'))):
        point, avg, area = improvements(minimum, step)
        data = row[name]
        assert (point, avg, area) == tuple(Q(data[key]) for key in
                                         ("point_lower", "square_mean_lower", "area_strict"))
        assert (avg > 0) == data["square_mean_strict"]
        assert data["status"] == ("improves" if point > 0 else "unresolved")


def packet_verify(data):
    spec, proof = data["spec"], data["proof"]
    assert tuple(map(Q, spec["L"])) == L and Q(spec["H"]) == H
    for i, c in enumerate([spec["target"], *spec["sources"]]):
        assert tuple(map(Q, c["s"])) == plus(T, D[i])
        assert Q(c["mean"]) == Q('.072' if i else '.72')
        assert Q(c["radius"]) == Q('.025') and Q(c["shift"]) == B-Q('.025')
        assert Q(c["tail"]) == Q(c["error"]) == Q('.001')
        frame = [tuple(map(Q, r)) for r in c["frame"]]
        expected = [(*R[i], Q('-1.25'), Q('3.25')), (*N[i], -1, 1)] if i else [
            (1, 0, -HALF, HALF), (0, 1, -HALF, HALF)]
        assert frame == expected
    assert len(spec["sources"]) == 3
    assert Q(proof["upper"]) == Q('.57') and Q(proof["mass"]) == M
    assert list(map(Q, proof["caps"])) == [C]*3
    assert list(map(Q, proof["weights"])) == [Q(1, 3)]*3
    groups = bands(Q('.57'))
    totals = sweep(groups)
    for j, poly in enumerate(proof["polygons"]):
        points = [tuple(map(Q, x)) for x in poly]
        assert all(-HALF <= x <= HALF and -HALF <= y <= HALF and
                   all(a*x+b*y <= c for a, b, c in groups[j]) for x, y in points)
        edges = list(zip(points, points[1:]+points[:1]))
        assert all((u-x)*(b-y) >= (v-y)*(a-x) for (x, y), (u, v) in edges for a, b in points)
        area = sum((a[0]-b[0])*(a[1]+b[1]) for a, b in edges)/2
        assert area == sum(v for k, v in enumerate(totals) if has(k, j+1))
    assert len(proof["polygons"]) == 3
    areas = [0]*8
    for cell in proof["cells"]:
        k = sum(1 << j for j in cell["active"])
        areas[k] = Q(cell["area"])
        low = min(sum(rho(i, w(p)) for i in I if has(k, i))*Q(1, 3) for p in A)
        assert low == Q(cell["min_covered"]) == 1-Q(cell["max_missing"])
    assert areas == totals
    assert Q(proof["slack"]) == relaxation(totals, M)[2]
    assert len(data["worlds"]) == 1
    physical = data["worlds"][0]
    assert tuple(map(Q, physical["p"])) == (Q('.05'), Q('-.05'))
    assert Q(physical["z"]) == 2 and Q(physical["base"]) == Q('.072')
    assert tuple(map(Q, physical["chart"])) == T
    tri = ((Q('-.01'), 0), (Q('.02'), Q('.005')), (Q('.005'), Q('.02')))
    assert len(physical["psfs"]) == 4
    for group in physical["psfs"]:
        ((mass, vertices),) = group
        assert mass == 1 and tuple(tuple(map(Q, pt)) for pt in vertices) == tri
        tri = tuple((-y, x) for x, y in tri)
    assert len(physical["tiles"]) == 16
    for j, tile in enumerate(physical["tiles"]):
        x, y = mul(3, D[j//4])
        r = Q('.45') if j < 4 else Q('.1')
        x -= r*(j % 4 < 2)
        y -= r*(j % 2 == 0)
        g = (('.822', '.912', '.902', '.852') if j < 4 else
             ('.048', '.084', '.093', '.063'))[j % 4]
        assert tuple(map(Q, tile)) == (x, x+r, y, y+r, Q(g))


def post(z, row):
    flux, mass = [Q(0)]*3, [Q(0)]*8
    cap = sweep(bands(z))
    for cell in row["cells"]:
        k = sum(1 << j for j in cell["active"])
        p = tuple(map(Q, cell["p"]))
        a = Q(cell["mass"])
        assert allowed(p) and a >= 0
        mass[k] += a
        for i in I:
            if has(k, i):
                flux[i-1] += rho(i, w(p))*a
    assert sum(mass) == M and all(a <= b for a, b in zip(mass, cap))
    assert flux == [Q(row["common_flux"])]*3
    value = relaxation(cap, M)[2]
    assert value == Q(row["minimax_gap"]) == flux[0]-C
    assert row["relaxed_feasible"] == (value <= 0)


def main():
    ev, packet = (json.loads(read(name)) for name in ("evidence.json", "proof.json"))
    files = ("area.py", "checks.py", "decision.py", "optimality.py", "polygon.py",
             "render.py", "replay.py", "run.py", "scenes.py", "optimality-plan.md",
             "prior.md", "protocol.md", "support-plan.md")
    assert {f: sha256(read(f)).hexdigest() for f in files} == ev["sha256_lf"]
    packet_verify(packet)
    print("Matched 13 LF-normalized hashes, PC01 inputs, 3 polygon areas, 6 nonempty cells and main world.")
    full = sum(min(1-dot(plus(T, D[i]), p) for p in A) for i in I)/3
    crude = full/(1+dot(T, L))
    for key in ("fixed", "pair"):
        rows = ev[key]["comparisons"]
        assert len(rows) == 3
        for j, row in enumerate(rows):
            width = Q(j, 50)
            assert Q(row["upper"]) == Q('.432')+Q('.95')*width
            if key == "fixed":
                areas = sweep([[(-x, -y, HALF-width)] for x, y in R[1:]])
                expected = relaxation(areas, M)
                independent = (M+areas[7]-1)*crude-C
                minima = (1, crude)
            else:
                c = 9*Q('.0562')/Q('.999')
                low, high = min(rho(2, w(p)) for p in A), max(rho(2, w(p)) for p in A)
                joint = (M-width)*low-c
                expected = (joint, M*low-width*high-c, joint)
                independent = (M-width)*Q(115, 168)-c
                minima = (low, Q(115, 168))
            assert minima == (Q(row["joint_min"]), Q(row["independent_min"]))
            assert expected == tuple(Q(row[k]) for k in ("slack_common", "slack_missing", "slack"))
            assert Q(row["slack_independent"]) == independent
            assert (expected[2] > 0) == (row["verdict"] == "excluded")
            scores(row)
    grid = ev["polygon"]
    for j, row in zip(range(47, 66), grid["grid"], strict=True):
        z = Q(j, 100)
        assert Q(row["upper"]) == z
        common, _, score = relaxation(sweep(bands(z)), M)
        assert (common, score) == (Q(row["slack_common"]), Q(row["slack"]))
        assert (score > 0) == (row["verdict"] == "excluded")
    for z in (Q('.57'), Q('.58')):
        post(z, grid["post_grid"][str(z)])
    scores(grid["best"])
    scores(grid["common_limit"])
    print("Matched 6 fixed comparisons, 19 grid rows, 2 primal allocations and 8 pairs of risk lower bounds.")
    ws = (Z, (Q('-.2'), 0), (Q('.1'), Q('-.15')), (Q('.1'), Q('.15')))
    subsets = ev["proper_subsets"]
    assert len(subsets) == 14
    for n in range(1, 4):
        for ids in combinations(range(4), n):
            item = subsets["".join(map(str, ids))]
            j = min(set(range(4))-set(ids))
            assert Q(item["z"]) == 0 and tuple(map(Q, item["p"])) == slope(ws[j])
            assert list(map(Q, item["means"])) == [Q('.072' if i else '.72') for i in ids]
    stress = ev["stress"]
    assert Q(stress["sidelobe"]["complete_core_tail_threshold"]) == 1-Q('.657')/M
    assert Q(stress["mean"]["required_bias"]) == -Q('.008')
    a57 = sweep(bands(Q('.57')))
    margins = {
        "mean": relaxation(a57, Q('.699'))[2]+C-9*Q('.092')/Q('.999'),
        "sidelobe": relaxation(a57, M)[2]+C-Q('.657')/Q('.9'),
        "shift": -C,
    }
    # The large registration budget rules out transverse universal coverage
    # in cameras 2 and 3. For camera 1 the flat z=.57 requires x >= .07;
    # transverse uncertainty also requires |y| <= .25.
    assert Q('1.5')*Q('.75') > 1
    assert (HALF-Q('.07'))*HALF < 1-M
    for k in ("mean", "sidelobe", "shift"):
        assert Q(stress[k]["margin"]) == margins[k] < 0
        for name, step in (("short", Q('.4')), ("long", Q('.92'))):
            data = stress[k]["scores"][name]
            zs = (2,) if k == "shift" else (2, 0)
            assert list(map(Q, data["point_witness_gains"])) == [improvements(z, step)[0] for z in zs]
    print("Matched 14 subsets, margins and reported point gains under 3 stress settings.")
    for name in ("proof.json", "evidence.json"):
        print(name, sha256(read(name)).hexdigest())


if __name__ == "__main__":
    main()
