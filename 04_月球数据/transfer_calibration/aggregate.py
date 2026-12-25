"""Summarize previously frozen results. No imagery is needed here."""
import argparse
import json

from evaluate import METHODS, load_fit, read_rows
from pair2010 import HERE, MODELS, ORDER, ROLES, SPLIT, emit, gb, np, single_cpu, table


def stats(x):
    return dict(n=len(x), wins=sum(float(v) > 0 for v in x),
                ties=sum(float(v) == 0 for v in x),
                median=float(np.median(x)) if x else None,
                q10=float(np.quantile(x, .1)) if x else None,
                q90=float(np.quantile(x, .9)) if x else None)


def pass_rule(row, threshold, wins=0):
    return bool(row["n"] >= 12 and row["median"] > threshold and row["wins"] >= wins)


def gates(d, edge_fraction):
    return dict(
        ncc=pass_rule(d["flat_vs_raw"], .10)
        and all(pass_rule(d["flat_vs_"+m], .05, 10) for m in ("up8", "down8")),
        shape=edge_fraction is not None and edge_fraction <= .10
        and all(pass_rule(d["mae_"+m+"_minus_stereo"], .25, 10) for m in ("flat", "inverted")))


def aggregate():
    _, west = load_fit()
    checks = json.loads((HERE/"checks.json").read_bytes())
    for file, digest in checks["hashes"].items():
        if file not in ("scores.csv", "sites.csv", "profiles.csv"):
            raise ValueError("unknown input")
        gb.guard_file(HERE/file, digest)
    rows = read_rows(HERE/"scores.csv")
    sites = read_rows(HERE/"sites.csv")
    if [(r["site"], r["model"]) for r in rows] != [(k, m) for k in ORDER for m in MODELS]:
        raise ValueError("wrong source denominator")
    if [r["site"] for r in sites] != ORDER or any(r["split"] != ROLES[r["site"]] for r in sites):
        raise ValueError("wrong site denominator")
    index = {(r["site"], r["model"]): r for r in rows}
    medians, contrasts, diagnostics = [], [], []
    decisions = {}
    training = [r for r in west if r["status"] == "ok"]
    report = dict(train_n=len(training), train_d_edge=sum(int(r["d_edge"]) for r in training),
                  train_h_edge=sum(int(r["h_edge"]) for r in training),
                  train_d_range_px=[f(float(r["d_px"]) for r in training) for f in (min, max)],
                  max_probe_px={i: max(float(r["max"+i+"_px"]) for r in sites if r["status"] == "ok")
                                for i in ("2", "3")})
    for split, keys in {**SPLIT, "all": ORDER}.items():
        good = [r for r in sites if r["site"] in keys and r["status"] == "ok"]
        for tag in METHODS:
            base = dict(split=split, shift=tag, scheduled=len(keys))
            h = [float(r[tag+"_h_med_m"]) for r in good]
            edges = sum(int(r[tag+"_edge"]) for r in good)
            edge_rate = edges/(25*len(h)) if h else None
            peaks = [float(r[tag+"_peak"]) for r in good]
            diagnostics.append(dict(**base, n=len(h), h_edge=edges, edge_fraction=edge_rate,
                                    median_local_h_m=stats(h)["median"], median_peak=stats(peaks)["median"]))

            def values(model, field):
                v = [index[key, model][field] for key in keys]
                return {k: float(x) for k, x in zip(keys, v) if x != ""}

            def ncc(model):
                return values(model, tag+"_ncc23")

            def mae(model):
                return values(model, tag+"_mae_m")

            for m in MODELS:
                c, a = list(ncc(m).values()), list(mae(m).values())
                medians.append(dict(**base, model=m, n_ncc=len(c), median_ncc=stats(c)["median"],
                                    n_mae=len(a), median_mae_m=stats(a)["median"]))

            delta = {}

            def contrast(name, a, b):
                vals = [a[k]-b[k] for k in keys if k in a and k in b]
                delta[name] = stats(vals)
                contrasts.append(dict(**base, contrast=name, **delta[name]))

            contrast("flat_vs_raw", ncc("flat"), values("flat", "raw_ncc23"))
            for m in ("down8", "down4", "up4", "up8"):
                contrast("flat_vs_"+m, ncc("flat"), ncc(m))
            for m in ("flat", "inverted", "slope", "tilt_minus", "tilt_plus"):
                contrast("stereo_vs_"+m, ncc("stereo"), ncc(m))
                contrast("mae_"+m+"_minus_stereo", mae(m), mae("stereo"))
            if split == "east" and tag != "raw":
                decisions[tag] = gates(delta, edge_rate)
    report["east"] = decisions
    report["fit_sha256"] = checks["fit_sha256"]
    return {"medians.csv": table(medians), "contrasts.csv": table(contrasts),
            "target.csv": table(diagnostics), "summary.json": emit(report)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    with single_cpu():
        for name, content in aggregate().items():
            if args.write:
                (HERE/name).write_bytes(content.encode())
            if (HERE/name).read_bytes() != content.encode():
                raise ValueError("changed aggregate "+name)
            print(name, "ok")
            if name.endswith(".json"):
                print(content)
