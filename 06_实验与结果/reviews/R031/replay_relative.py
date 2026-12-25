"""R031, stage 2. Invoke the unchanged stage-1 engine on the single authorized Git blob."""
import argparse
import hashlib
import io
import json
import math
import subprocess
from collections import Counter
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FROZEN = "17fbfa1c1f0283dd370aaf9550451f562b5043fb"
ENGINE_SHA256 = "0b2478dda470953625679d0ba7e6821ed0b6f41d2e626563a2da3524d1b7aa0c"
OBJECT = "ddd574cefe2c471abd41d20db03b8ff86767d753:06_实验与结果/replication/E008_release/relative.json"
DIGEST = "6419a8d5d3f0dfeb37cb5a331ecc969edda1ee11b3d6ad43d428df9391fedf78"
SIZES = {"coverage": 136, "measures": 816, "limits": 2040, "edges": 10316}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(test, message):
    if not test:
        raise ValueError(message)


require(sha((ROOT / "blind.py").read_bytes()) == ENGINE_SHA256, "engine digest")
import blind as b

require(Path(b.__file__).resolve() == ROOT / "blind.py", "engine location")


def near(a, z):
    require(math.isclose(a, z, rel_tol=1e-11, abs_tol=1e-9), "arithmetic discrepancy")


def verify_scopes(tables):
    key = ("domain", "kind", "scope")
    by_range = {tuple(r[k] for k in key): r for r in tables["coverage"]}
    require(len(by_range) == 136, "coverage ranges")
    for fmt in ("measures", "limits"):
        for row in tables[fmt]:
            cov = by_range[tuple(row[k] for k in key)]
            for k in ("edges", "kept", "weight", "retained"):
                require(row[k] == cov[k], "mismatched support")
            require(row["complete"] == cov["all_edges_available"], "completeness")
            if fmt == "limits":
                require(row["latent_lo_m"] <= row["service_lo_m"] <= row["service_hi_m"]
                        <= row["latent_hi_m"], "outer bounds")
    by_method = {tuple(r[k] for k in (*key, "method")): r for r in tables["measures"]}
    require(len(by_method) == 816, "measure ranges")
    for d in b.DOMAINS:
        for kind in ("same", "cross"):
            for m in b.METHODS:
                full = by_method[d, kind, "all", m]
                total = Fraction(full["retained"])
                fields = ["mae", "mean_error"] + ([] if m == "gs" else ["G", "T", "C", "D"])
                for field in fields:
                    col = field + "_orig_m"
                    value = full[col]
                    if total:
                        near(value, float(total) * full[field + "_cond_m"])
                    parts = [by_method[d, kind, str(o), m][col] for o in b.ORBITS]
                    near(value, math.fsum(parts))
                    for o, x in zip(b.ORBITS, parts, strict=True):
                        near(value, x + by_method[d, kind, "omit_" + str(o), m][col])
                if m != "gs":
                    near(full["G_orig_m"], full["mae_orig_m"] - by_method[d, kind, "all", "gs"]["mae_orig_m"])
                if not full["complete"]:
                    require(full["full_scope_mae_m"] is None and full.get("full_scope_gain_m") is None,
                            "incomplete scope published")


def rational_check(pack, sheet, tables):
    """Check, never replace, the frozen full-range measures using exact input fractions."""
    mm = {r["key"]: r["relative_mm"] for r in sheet["records"]}
    measures = {(r["domain"], r["kind"], r["method"]): r for r in tables["measures"]
                if r["scope"] == "all"}
    count = 0
    largest = 0.0
    for d, vals in pack.values.items():
        for kind in ("same", "cross"):
            pairs = []
            for edge, weight in pack.weights.items():
                if edge.kind != kind:
                    continue
                a, z = edge.a, edge.b
                if None in (mm[a], mm[z], vals[a], vals[z]):
                    continue
                truth = Fraction(mm[z] - mm[a], 1000)
                errors = tuple(Fraction(y) - Fraction(x) - truth
                               for x, y in zip(vals[a], vals[z], strict=True))
                pairs.append((weight, errors))
            for i, m in enumerate(b.METHODS):
                out = measures[d, kind, m]
                require(len(pairs) == out["kept"], "eligibility")
                require(sum(w for w, _ in pairs) == Fraction(out["retained"]), "weight")
                targets = {"mae": sum(w * abs(es[i]) for w, es in pairs),
                           "mean_error": sum(w * es[i] for w, es in pairs)}
                if m != "gs":
                    targets["G"] = sum(w * (abs(es[i]) - abs(es[3])) for w, es in pairs)
                    targets["T"] = sum(w * abs(abs(es[i]) - abs(es[3])) for w, es in pairs)
                    targets["D"] = sum(w * abs(es[i] - es[3]) for w, es in pairs)
                    inside = [w for w, es in pairs if es[i] * es[3] < 0]
                    require(len(inside) == out["between"] and sum(inside) == Fraction(out["between_mass"]),
                            "strict open gap")
                for field, exact in targets.items():
                    value = out[field + "_orig_m"]
                    near(value, float(exact))
                    largest = max(largest, abs(value - float(exact)))
                    count += 1
    return {"checked_original_sums": count, "max_abs_difference_m": largest}


def calculate():
    pack = b.bundle()
    raw = subprocess.check_output(["git", "--no-replace-objects", "show", "--no-textconv",
                                   "--no-ext-diff", OBJECT], cwd=ROOT)
    require(sha(raw) == DIGEST, "relative digest")
    sheet = b.decode(raw)
    ref = b.parse_sheet(pack, sheet)
    mm, issues = ref
    statuses = Counter(issues.get(k, "valid") for k in pack.order)
    n = len({pack.points[k]["site"] for k, v in mm.items() if v is not None})
    meta = dict(stage=2, source=OBJECT, relative_sha256=DIGEST, relative_bytes=len(raw),
                engine_commit=FROZEN, engine_sha256=ENGINE_SHA256, prediction=pack.metadata,
                point_status=dict(statuses), sites_with_reading=n, tables={})
    files, tables = {}, {}
    for fmt, size in SIZES.items():
        rows = list(b.tabulate(pack, ref, "sheet_sha256_" + DIGEST, fmt))
        require(len(rows) == size, "row count " + fmt)
        buf = io.StringIO()
        b.write_csv(iter(rows), buf)
        content = buf.getvalue().encode("utf-8")
        meta["tables"][fmt] = dict(rows=size, sha256=sha(content), archived=fmt != "edges")
        if fmt != "edges":
            files["blind_" + fmt + ".csv"] = content
            tables[fmt] = rows
    verify_scopes(tables)
    meta["arithmetic_check"] = rational_check(pack, sheet, tables)
    files["blind_result.json"] = b.canonical(meta)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create", action="store_true", help="Create once. Default verifies exact bytes.")
    args = parser.parse_args()
    files = calculate()
    if args.create:
        require(not any((ROOT / name).exists() for name in files), "refusing to overwrite")
        for name, raw in files.items():
            with (ROOT / name).open("xb") as out:
                out.write(raw)
    for name, raw in files.items():
        require(raw == (ROOT / name).read_bytes(), "changed " + name)
        print(name, len(raw), sha(raw))
    print(json.dumps(b.decode(files["blind_result.json"])["arithmetic_check"], sort_keys=True))


if __name__ == "__main__":
    main()
