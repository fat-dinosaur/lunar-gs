"""Post-hoc mixed-support guard and independent sparse ray implementation check."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from run_wide import HERE, gb_cases, np, single_cpu, synthetic_cases

SUPPLEMENT = "e17040a12216e19b6a8f85946b2e7d8bca0eda7c87765fd5c05cc1f89ce40c72"


def read(name):
    return list(csv.DictReader((HERE/name).read_text(encoding="utf8").splitlines()))


def describe(rows):
    errors = [float(q["error_m"]) for q in rows if q.get("error_m") not in (None, "")]
    return dict(scheduled=len(rows), ok=sum(r["status"] == "ok" for r in rows),
                median_error_m=float(np.median(errors)) if errors else None,
                p90_error_m=float(np.quantile(errors, .9)) if errors else None,
                max_error_m=max(errors) if errors else None)


def local_check(group, generator):
    previous = {r["case"]: r for r in read(group+".csv")}
    before = read(group+"_queries.csv")
    after = []
    for rec, qs, _ in generator:
        old = previous[rec["case"]]
        if old["ties_sha256"] != rec["ties_sha256"] or rec["status"] != old["status"]:
            raise ValueError("guard must not change matching or triangulation")
        after.extend(qs)
    changes = []
    for a, b in zip(before, after, strict=True):
        if (a["case"] != b["case"] or abs(float(a["x0"])-b["x0"]) > 1e-6
                or abs(float(a["y0"])-b["y0"]) > 1e-6):
            raise ValueError("different sampling grid")
        if a["status"] != b["status"]:
            if a["status"] != "ok" or b["status"] != "mixed_support":
                raise ValueError("unexpected transition")
            changes.append(dict(**b, original_height_m=a["height_m"], original_error_m=a.get("error_m")))
        elif a["status"] == "ok" and abs(float(a["height_m"])-b["height_m"]) > 1e-6:
            raise ValueError("guard changed height")
    def positive(q):
        return [r for r in q if not r["case"].startswith("N")]
    return dict(before=describe(positive(before)), guarded=describe(positive(after)), rejected=changes)


def ray_check(shared):
    path = HERE.parent/"transfer_tiles"
    sys.path.insert(0, str(path))
    try:
        import gb_context as gb
    finally:
        sys.path.pop(0)
    if gb.HERE != path:
        raise RuntimeError("require GB camera module")
    index = read("gb.csv")
    sample = read("gb_sample.csv")
    fixed = float(index[0]["delta_px"])
    results = {}
    with gb.session(HERE.parents[1]/"local", shared) as ctx:
        pb, cameras, *_ = ctx
        a, b = [cameras[pid] for pid in gb.SECONDARY]
        for meta in index:
            key = meta["case"]
            rows = [r for r in sample if r["case"] == key]
            differences, fixed_gaps = [], []
            for r in rows:
                x, u = (float(r[f"x{i}"])+float(meta["x_origin"]) for i in (0, 1))
                y, v = (float(r[f"y{i}"])+float(meta[f"first{i}"]) for i in (0, 1))
                def at(d):
                    return pb.triangulate(a.ray(x, y+d/2), b.ray(u, v-d/2))
                fixed_gaps.append(at(fixed)[1])
                if int(r["accepted"]):
                    xyz, gap, _ = at(float(meta["delta_px"]))
                    differences.append([abs(np.linalg.norm(xyz)-pb.R0-float(r["height_m"])),
                                        abs(gap-float(r["gap_m"]))])
            if len(rows) != 32 or not differences or np.max(differences) > .001:
                raise ValueError("ray comparison failed")
            results[key] = dict(n=len(rows), n_accepted=len(differences),
                                max_abs_height_gap_m=np.max(differences, axis=0).tolist(),
                                median_gap_first_delta_m=float(np.median(fixed_gaps)))
    return results


def verify(shared):
    if hashlib.sha256((HERE/"supplement.json").read_bytes()).hexdigest() != SUPPLEMENT:
        raise ValueError("supplement changed")
    return dict(stage="post hoc", synthetic_positive=local_check("synthetic", synthetic_cases(True)),
                gb=local_check("gb", gb_cases(shared, True)), sample_ray_check=ray_check(shared))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared", default="../../..")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    with single_cpu():
        result = verify(Path(args.shared).resolve())
        text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n"
        output = HERE/"diagnostics.json"
        if args.write:
            output.write_bytes(text.encode())
        if output.read_bytes() != text.encode():
            raise ValueError("supplement changed")
        print(text)
