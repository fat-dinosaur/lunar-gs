"""SP01 only. Create synthetic E008 inputs from the frozen public geometry."""
import argparse
from copy import deepcopy
import csv
from fractions import Fraction
import hashlib
from io import BytesIO, StringIO
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import ModuleType

import numpy as np

import pressure as sp

HERE = Path(__file__).resolve().parent
TREE = HERE.parents[1]
ROOT = TREE.parents[2] if TREE.parent.parts[-2:] == ("local", "worktrees") else TREE
GEOMETRY = ROOT / "04_月球数据" / "lunokhod_sites"


def pinned(path, digest):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != digest:
        raise RuntimeError("public fixture dependency changed")
    return raw


def read_public():
    def rows(name, digest):
        data = pinned(GEOMETRY / name, digest).decode("utf-8-sig")
        return csv.DictReader(StringIO(data))

    centers = rows("centers.csv", "13029d0d57efc5267cd55c796c2a21fa7ee205088bad5feda724a37b31210faf")
    points = rows("points.csv", "ced1281cb11ba270678296d890c28464f031de4ebc9a09deb59e03d14e48b2af")
    edges = rows("edges.csv", "e053ec847e5f4020cac2e14a908eab03b7b14456de7690a44c6bbac2ad3970df")
    positions, by_site = [], {}
    for i, c in enumerate(centers, 1):
        positions.append(dict(key=f"{i:03d}", site=c["site"], orbit=int(c["orbit"]),
                              frames=int(c["frames"]), lon_E=float(c["lon_e_deg"]),
                              lat_N=float(c["lat_n_deg"]), point_keys=c["point_keys"].split("|"),
                              same_edges=int(c["same_edges"])))
        by_site[c["site"]] = []
    for e in edges:
        if e["kind"] == "same":
            by_site[e["site"]].append(dict(key_a=e["key_a"], key_b=e["key_b"],
                                           bin15=int(e["bin15"]), inv_weight=int(e["inv_weight"]),
                                           baseline_m=float(e["distance_m"])))
    return positions, {p["key"]: p for p in points}, by_site


def geometry_digest(positions, by_site):
    frozen = [[p["key"], p["site"], p["orbit"], p["frames"], p["point_keys"],
               sorted([e["key_a"], e["key_b"], e["bin15"], e["inv_weight"]]
                      for e in by_site[p["site"]])] for p in positions]
    return hashlib.sha256(json.dumps(frozen, separators=(",", ":")).encode()).hexdigest()


def contract():
    path = ROOT / "05_算法代码" / "double_right_image" / "contract.py"
    src = pinned(path, "5779503e0a2d2c86ad882a10996c926a2d762a8b302eb25597b2384780336388")
    c = ModuleType("_sp01_synthetic_contract")
    c.__file__ = str(path)
    exec(compile(src, str(path), "exec", dont_inherit=True), vars(c))
    return c


def direction(orbit):
    return np.array([3 if orbit % 2 else -3, 4 if orbit % 3 else -4])


def files(c, pack):
    stream = BytesIO()
    np.savez_compressed(stream, **pack)
    ids = {}
    for name, a in pack.items():
        header = c.encode([a.dtype.str, list(a.shape)])
        ids[name] = c.sha(header + np.ascontiguousarray(a).tobytes())
    return {"maps.npz": dict(sha256=c.sha(b"synthetic-no-maps"), arrays={}),
            "pressure.npz": dict(sha256=c.sha(stream.getvalue()), arrays=ids)}


def synthetic(c, public, kind):
    """Populate only the fields used by read_seal and analyze. No actual data."""
    positions, points, pairs = public
    axis = np.arange(-8, 9, dtype=float)*.75
    x, y = np.meshgrid(axis, axis)
    job = dict(purpose="synthetic SP01 validation only", pattern=kind)
    digest = c.sha(c.encode(job))
    rows, packs, ref = [], {}, {}
    for p in positions:
        station, orbit = p["key"], p["orbit"]
        keys = p["point_keys"]
        m = len(keys)
        z = np.zeros((m, 6, 17, 17))
        mask = np.ones((m, 17, 17), bool)
        failed = kind == "partial" and station == "001"
        if failed:
            mask[:] = False
        spots = []
        for j, k in enumerate(keys):
            point = points[k]
            record, spot = int(point["record"]), int(point["spot"])
            h = (record % 17)*.25 + spot*.125
            ref[k] = h
            if kind == "partial":
                if (station in ("001", "002") and j == 0) or orbit == 1028:
                    ref[k] = None
                if station == "004" and j == 0:
                    mask[j, 0, 0] = False
            dx, dy = direction(orbit)
            z[j, 3] = h + spot*(.25 + (x-y)/128)
            z[j, 4] = z[j, 3] + spot*(.75 + (dx*x+dy*y)/64)
            if kind == "kinks":
                # Nonsmooth comparison and many zero lines, no scientific error model.
                z[j, 3] = h + np.sin(.25*x-spot*.73) + np.cos(.61*y+record%13)
                z[j, 4] = h + np.cos(.19*y+spot*.61) + np.sin(.54*x+record%7)
            z[j] = np.where(mask[j], z[j], np.nan)
            nominal = z[j, :, 8, 8].tolist() if not failed else [None]*6
            if not failed and kind != "kinks":
                nominal[4] += spot*1e-7  # Detect accidental table-center substitution.
            stats = {}
            for r, u, v in ((3, 4, 13), (6, 0, 17)):
                box = not failed and not (kind == "partial" and station in ("003", "004")
                                          and j == 0 and r == 6)
                stats[str(r)] = dict(slice=[u, v], circle_full=not failed, box_full=box,
                                     nodes_full=int(mask[j, u:v, u:v].sum()),
                                     interpolation_m=[0., 0., 0., .001, .002, 0.] if box else None,
                                     numerical_m=[0., 0., 0., 2e-8, 3e-8, 0.] if box else None)
            spots.append(dict(key=k, record=record, spot=spot,
                              lon_E=float(point["lon_e_deg"]), lat_N=float(point["lat_n_deg"]),
                              es_m=[float(point["east_m"]), float(point["south_m"])],
                              common=dict(disc_full=not failed, disc_m=nominal), pressure=stats))
        b = c.binding(p, digest)
        packs[station] = dict(key=np.array(keys), axis_m=axis, disc_m=z, full=mask)
        rows.append(dict(binding=b, signature=c.sha(c.encode(b)), files=files(c, packs[station]),
                         result=dict(status="synthetic-refusal" if failed else "ok"),
                         spots=spots, same_edges=deepcopy(pairs[p["site"]])))
    # Exercise the actual public reader on 220 freshly generated synthetic files.
    with TemporaryDirectory(dir=HERE, prefix="sp01-synthetic-") as d:
        base = Path(d)
        entries = []
        for row, p in zip(rows, positions, strict=True):
            key = p["key"]
            sha = c.write(base / (key+".json"), c.encode(row))
            entries.append(dict(key=key, site=p["site"], status=row["result"]["status"],
                                receipt_sha256=sha))
        manifest = dict(schema=c.SCHEMA, job=job, job_sha256=digest, records=entries)
        seal = c.write(base / "prediction.json", c.encode(manifest))
        _, checked_rows = c.read_seal(base, seal)
    return checked_rows, packs, ref


def invoke(rows, packs, ref):
    for pack in packs.values():
        for array in pack.values():
            array.flags.writeable = False
    before = json.dumps([rows, ref], allow_nan=False)
    t0 = perf_counter()
    report = sp.analyze(rows, packs, ref)
    print("analyze seconds", round(perf_counter()-t0, 3))
    assert before == json.dumps([rows, ref], allow_nan=False)
    serialized = json.dumps(report, allow_nan=False, sort_keys=True)
    assert json.loads(serialized) == report
    assert all(k not in serialized for k in ref)
    assert all(k not in serialized for k in ('"key_a"', '"key_b"', '"disc_m"', '"es_m"'))
    return report["radii"]



def toy():
    """Two frames cancel under sharing. Additional kinks force a budget stop."""
    axis = np.arange(-8, 9, dtype=float)*.75
    x, y = np.meshgrid(axis, axis)

    def solve(pairs, radius=6):
        edges = []
        for i, (inv, gs) in enumerate(pairs):
            a = np.zeros((6, 17, 17))
            b = np.zeros_like(a)
            b[4], b[3] = inv, gs
            if radius == 3:
                for z in (a, b):
                    z[:, (abs(x) > 3) | (abs(y) > 3)] = np.nan

            def spot(z):
                margin = dict(interpolation_m=[0.]*6, numerical_m=[0.]*6)
                return dict(common=dict(disc_m=z[:, 8, 8].tolist()), pressure={str(radius): margin})

            edges.append(sp._Edge(Fraction(1, len(pairs)), i, spot(a), spot(b), a, b, 0.))
        return sp._solve(0, edges, radius)

    for axis_field in (x, y):
        border = solve([(9.+axis_field, 9.)], 3)
        np.testing.assert_allclose(border["table_witness_m"], [-3., 3.], atol=1e-12, rtol=0)
        assert border["replay_discrepancy_cap_m"] < 1e-12

    cancellation = solve([(9.+x, 9.), (9.-x, 9.)])
    assert np.max(np.abs(cancellation["table_witness_m"])) < 1e-12
    assert max(cancellation["table_gap_m"]) < 1e-8
    v = solve([(x-.18, 0.), (y+.36, 0.)])
    brackets(v, [0., 3.*math.sqrt(2.)+.27])
    assert v["splits"] > 0 and v["converged"]
    wave = np.cos(x*np.pi/.75)
    pairs = [(wave+a, 0.) for a in (0., .4)] + [(0., wave+a) for a in (0., .4)]
    budget = solve(pairs)
    brackets(budget, [0., 0.])
    assert not budget["converged"] and budget["splits"] == 512 and budget["stop"] == "budget"
    return dict(isolated_3m_square_xy_replay=True,
                shared_witness_m=rounded(cancellation["table_witness_m"]), independent_m=[-6, 6],
                kink_splits=v["splits"], budget_splits=budget["splits"],
                budget_gap_m=rounded(budget["table_gap_m"]), stop=budget["stop"])


def rounded(pair):
    return [round(v, 12) for v in pair]


def brackets(d, exact):
    lo, hi = d["table_outer_m"]
    a, b = d["table_witness_m"]
    assert lo <= exact[0] <= a+1e-12 and b-1e-12 <= exact[1] <= hi



def check_closed_form(public, radii, partial):
    """Independent coefficient from public channel numbers and known omissions."""
    positions, _, pairs = public
    out = {}
    for r in (3, 6):
        groups = radii[str(r)]["tracks"]
        agg = radii[str(r)]["aggregate"]
        masses = {k: Fraction() for k in groups}
        coefficients = masses.copy()
        for p in positions:
            k, i = str(p["orbit"]), int(p["key"])
            for e in pairs[p["site"]]:
                a, b = e["key_a"], e["key_b"]
                blocked = i == 2 or (r == 6 and i in (3, 4))
                if partial and (i == 1 or k == "1028" or (blocked and p["point_keys"][0] in (a, b))):
                    continue
                masses[k] += Fraction(1, e["inv_weight"])
                coefficients[k] += Fraction(int(b[-1])-int(a[-1]), e["inv_weight"])

        def check(k, group, mass, coeff, total):
            assert sum(map(Fraction, group["weight_exact"].values())) == total
            assert Fraction(group["weight_exact"]["available"]) == mass
            if not mass:
                assert group["status"] == "empty" and group["full"] is group["partial"] is None
                return
            full = mass == total
            assert group["status"] == ("complete" if full else "partial_only")
            assert group["partial" if full else "full"] is None
            d = group["full" if full else "partial"]
            exact = float(coeff)*(.75 + np.array([-1., 1.])*r*5/64)
            brackets(d, exact)
            np.testing.assert_allclose(d["table_witness_m"], exact, atol=2e-12, rtol=0)
            assert max(d["table_gap_m"]) < 1e-8
            assert abs(d["nominal_m"] - float(coeff)*(.75+1e-7)) < 1e-13
            assert abs(d["table_zero_m"] - float(coeff)*.75) < 1e-13
            eta = float(mass)*.0060001
            assert abs(d["interpolation_m"] - float(mass)*.006) < 1e-15
            assert abs(d["numerical_m"] - float(mass)*1e-7) < 1e-19
            assert abs(d["source_error_m"]-eta) < 1e-15
            for field, expected in (
                ("source_outer_m", d["table_outer_m"] + np.array([-eta, eta])),
                ("source_inner_endpoints_m", exact + np.array([eta, -eta])),
                ("source_gap_m", np.array(d["table_gap_m"]) + 2*eta),
            ):
                np.testing.assert_allclose(d[field], expected, atol=2e-12, rtol=0)
            if k is not None:
                vector = r*direction(int(k))/5
                np.testing.assert_allclose(d["shifts_es_m"], [-vector, vector], atol=2e-11, rtol=0)

        assert len(groups) == 8 and agg["edges"] == 696
        for k, group in groups.items():
            check(k, group, masses[k], coefficients[k], Fraction(1, 8))
        check(None, agg, sum(masses.values()), sum(coefficients.values()), Fraction(1))
        if partial:
            assert agg["counts"] == dict(available=637 if r == 3 else 635,
                                         box_only=1 if r == 3 else 3,
                                         reference_only=57, both_missing=1)
        score = agg["partial" if partial else "full"]
        out[str(r)] = dict(status=agg["status"], counts=agg["counts"],
                           original_weight=agg["weight_exact"]["available"],
                           coefficient=str(sum(coefficients.values())),
                           **{f: rounded(score[f]) for f in (
                               "table_witness_m", "table_outer_m", "table_gap_m",
                               "source_outer_m", "source_gap_m")})
    return out


def check_kinks(public, inputs, radii):
    """Independent enumeration of every in-disk lattice node for each orbit."""
    positions, _, pairs = public
    _, packs, ref = inputs
    grid = {}
    for p in positions:
        pack = packs[p["key"]]
        by_key = dict(zip(pack["key"], pack["disc_m"], strict=True))
        surface = grid.setdefault(str(p["orbit"]), np.zeros((17, 17)))
        for edge in pairs[p["site"]]:
            a, b = edge["key_a"], edge["key_b"]
            loss = abs(by_key[b]-by_key[a]-(ref[b]-ref[a]))
            surface += (loss[4]-loss[3])/edge["inv_weight"]
    summary = {}
    x, y = np.meshgrid(np.arange(-8, 9)*.75, np.arange(-8, 9)*.75)
    for r in (3, 6):
        d = radii[str(r)]
        keep = np.hypot(x, y) <= r
        for k, surface in grid.items():
            result = d["tracks"][k]["full"]
            lo, hi = result["table_outer_m"]
            assert lo <= surface[keep].min() and hi >= surface[keep].max()
            assert abs(result["nominal_m"]-surface[8, 8]) < 1e-12
            assert result["splits"] <= 512
        agg = d["aggregate"]["full"]
        assert agg["splits"] > 0 and agg["replay_discrepancy_cap_m"] < 1e-12
        summary[str(r)] = dict(nodes_per_track=int(keep.sum()), splits=agg["splits"],
                               converged=agg["converged"], gap_m=rounded(agg["table_gap_m"]))
    return summary


def invalid_and_empty(c, inputs):
    rows, packs, ref = inputs
    failed = []

    def reject(name, r=rows, p=packs, values=ref):
        try:
            sp.analyze(r, p, values)
        except ValueError:
            failed.append(name)
            return
        raise AssertionError(name)

    key = rows[0]["spots"][0]["key"]
    reject("reference inventory", values={k: v for k, v in ref.items() if k != key})
    reject("reference NaN", values={**ref, key: float("nan")})
    reject("receipt order", r=rows[::-1])
    reject("pack mapping", p={**packs, "001": packs["002"]})
    row = deepcopy(rows[0])
    e = row["same_edges"][0]
    e["key_a"], e["key_b"] = e["key_b"], e["key_a"]
    reject("directed edge reversal", r=[row, *rows[1:]])
    row = deepcopy(rows[0])
    row["spots"][0]["pressure"]["3"]["numerical_m"][4] = -1.
    reject("negative error", r=[row, *rows[1:]])
    pack = deepcopy(packs["001"])
    pack["disc_m"][0, 0, 0, 0] += .5
    reject("stale digest", p={**packs, "001": pack})
    pack["full"][0, 0, 0] = False
    row = deepcopy(rows[0])
    row["files"] = files(c, pack)
    reject("mask inconsistency", r=[row, *rows[1:]], p={**packs, "001": pack})
    empty = invoke(rows, packs, dict.fromkeys(ref))
    for d in empty.values():
        for g in [d["aggregate"], *d["tracks"].values()]:
            assert g["status"] == "empty" and g["full"] is None and g["partial"] is None
            assert g["counts"]["available"] == 0
    return failed


def verify():
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    start = perf_counter()
    public = read_public()
    positions, points, edges = public
    c = contract()
    assert geometry_digest(positions, edges) == sp.GEOMETRY
    summary = dict(purpose="SP01 synthetic only, no real predictions or reference",
                   reader=c.SCHEMA, geometry_sha256=sp.GEOMETRY,
                   counts=dict(stations=len(positions), keys=len(points),
                               frames=sum(p["frames"] for p in positions),
                               same_edges=sum(map(len, edges.values()))))
    for kind in ("affine", "partial", "kinks"):
        inputs = synthetic(c, public, kind)
        radii = invoke(*inputs)
        if kind == "kinks":
            summary[kind] = check_kinks(public, inputs, radii)
        else:
            summary[kind] = check_closed_form(public, radii, kind == "partial")
        if kind == "affine":
            summary["rejections"] = invalid_and_empty(c, inputs)
            summary["empty_has_no_bound_or_witness"] = True
        del inputs
    summary["toy"] = toy()
    print("verification seconds", round(perf_counter()-start, 3))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true", help="write synthetic checks.json")
    args = parser.parse_args()
    result = verify()
    path = HERE / "checks.json"
    if args.save:
        path.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n",
                        encoding="utf-8", newline="\n")
    else:
        assert json.loads(path.read_text(encoding="utf-8")) == result
    print("SP01 synthetic checks passed")
