"""Compare by identity, never by row number. This entry point alone reads the released report."""
import csv
import io
import json
from collections import Counter, defaultdict
from locked import HERE, LOCAL, REV, SIM, PACK, METHODS, plain, check, committed, sha, asjson
from measure import store


def index(rows, fields):
    entries = {tuple(r[f] for f in fields.split()): r for r in rows}
    check(len(entries) == len(rows), "duplicate key")
    return entries


def read(path, fields):
    return index(list(csv.DictReader(io.StringIO(plain(path).read_text(encoding="utf-8-sig")))), fields)


def compare():
    base = LOCAL/"report"
    report = json.loads(plain(base/"summary.json").read_bytes())
    decision = json.loads((HERE/"first.json").read_bytes())
    check(decision["revision"] == REV and report["split"] == "test", "version")
    check(report["prediction_sha256"] == decision["sha256"], "prediction identity")
    for k in ("n", "qualified", "dangerous", "proceed"):
        check(decision[k] == report[k], k)
    tables = ("locations", "methods", "edges", "bearings", "sectors")
    for t in tables:
        name = t+".csv"
        check(sha(plain(base/name).read_bytes()) == report["tables_sha256"][name], name)
    maxima, counts = defaultdict(float), Counter()
    def test(a, b, kind, tol=1.e-9):
        counts[kind] += 1
        if a is None or b is None or a == "" or b == "" or isinstance(a, bool) or str(a) in ("True", "False"):
            check(str(a) == str(b), f"{kind} incompatible blank or boolean {a}, {b}")
        else:
            delta = abs(float(a)-float(b))
            check(delta <= tol, f"{kind} deviation {delta}, {a}, {b}")
            maxima[kind] = max(maxima[kind], delta)

    def align(a, b, ours, theirs, n):
        pa, pb = read(HERE/(a+".csv"), ours), read(base/(b+".csv"), theirs)
        check(pa.keys() == pb.keys() and len(pa) == n, "missing rows "+b)
        return [(key, x, pb[key]) for key, x in pa.items()]

    def columns(x, y, spec, kind, tol=1.e-9):
        for names in spec.split():
            pieces = names.split("/")
            test(x[pieces[0]], y[pieces[-1]], kind, tol)

    seals = json.loads(committed(SIM+"/manifest.json"))["cases"]
    for (k,), x, y in align("cases", "locations", "case", "key", 5):
        r = json.loads(committed(f"{PACK}/{k}/receipt.json"))["result"]
        for name in ("truth_sha256", "image_sha256"):
            check(y[name] == seals[int(k)-1][name], "report binding")
        columns(x, y, "height_ref_m/reference_center_m row_ref/reference_bias_px dz_m/error_m db_row/row_error_px "
                "common/n_common coverage/common_fraction qualified dangerous init_missing/missing_init orientation_lost "
                "sparse_n/sparse_support sparse_dz_m/sparse_error_m sparse_db_row/sparse_row_error_px", "location")
        for kind in ("balanced", "intensity"):
            check(y[kind+"_status"] == r["modes"][kind]["status"], "search")
            for field in ("n_heights", "n_evaluated", "first_m", "last_m", "gap"):
                test(r["modes"][kind][field], y[kind+"_"+field], "search")
        for name in ("sparse_status", "status"):
            check(x[name] == y[name], name)
        check(x["comparison"] == y["sparse_comparison"], "sparse")
        test(r["chosen"]["height_m"], y["chosen_m"], "location")
        test(r["chosen"]["bias_px"], y["chosen_bias_px"], "location")
        test(x["disc_ok"], y["nominal_full"], "case_support")

    for _, x, y in align("sectors", "sectors", "case sector", "key bin45", 45):
        columns(x, y, "planned/cells missing orientation_lost", "sector", 0)
    tag, other = "case domain method", "key domain method"
    for (_, _, name), x, y in align("surfaces", "methods", tag, other, 60):
        columns(x, y, "n coverage mae_m signed_m/signed_mean_m rmse_m p95_m/p95_abs_m max_m/max_abs_m "
                "center_truth_m/reference_center_m center_m center_err_m/center_error_m", "surface")
        columns(x, y, "d5_truth_m/reference_disc_m d5_m/disc_m d5_err_m/disc_error_m", "center_disc")
        if name != "plane":
            test(x["excluded"], y["orientation_failed_finite"], "finite_mask", 0)
    for (k, _, _), x, y in align("edge_summary", "methods", tag, other, 60):
        columns(x, y, "n_spots/spots n_edges/edges", "denominator", 0)
        if int(x["located"]) == int(x["n_spots"]):
            columns(x, y, "spots_full edges_full edge_mae_weighted_m", "pair_aggregate", 1.e-7)
        else:
            check(k == "2" and not y["edge_mae_weighted_m"], "missing edge score")
    unknown = []
    keys = " key_a key_b"
    for (k, d, m, a, b), x, y in align("edges", "edges", tag+keys, other+keys, 192):
        columns(x, y, "baseline_m inv_weight bin15", "edge_metadata")
        if x["full"] == "":
            unknown.append([k,d,m,a,b])
            check(y["full"] == "False" and not y["estimate_delta_m"] and not y["signed_error_m"],
                  "unverified pair should not have been scored")
        else:
            columns(x, y, "computed_distance_m/baseline_m", "conditional_distance", 1.e-6)
            columns(x, y, "reference_delta_m estimate_delta_m err_m/signed_error_m full", "conditional_pair", 1.e-7)
    for _, x, y in align("bearings", "bearings", "case bin15", "key bin15", 60):
        test(x["planned"], y["planned"], "bin_plan", 0)
        if not int(x["unknown"]):
            test(x["unsupported"], y["unsupported"], "bin_missing", 0)

    # Check consistency of all archived forecast spot integrals, including the three held out in localisation.
    peaks = {}
    discs = read(HERE/"discs.csv", "case domain method point")
    for method in METHODS:
        peaks[method] = max(abs(float(row["receipt_minus_calc_m"])) for (_, dom, k, _), row in discs.items()
                            if k == method and dom == "common" and row["receipt_minus_calc_m"])
    return {"comparison.json": asjson(dict(reference_report_sha256=sha((base/"summary.json").read_bytes()),
                    report_summary_agrees=True, tables_sha256=report["tables_sha256"],
                    comparisons=dict(counts), max_abs_numeric_difference=dict(maxima),
                    max_abs_forecast_spot_delta_m=peaks,
                    independent_original_xy=False, paired_differences_conditional=True,
                    pairs_without_candidate_locations=len({(r[0], *r[3:]) for r in unknown}),
                    unlocated_edge_rows=len(unknown)))}


if __name__ == "__main__":
    import sys
    store(compare(), sys.argv[1:] == ["--create"])
    print("Locked report comparison verified")
