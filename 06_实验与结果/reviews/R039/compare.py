"""R039 public-only reconciliation. Never execute author code or read a private score folder."""
from collections import Counter, defaultdict
import csv
import io
import json
import math
import struct
import subprocess
import sys
from decimal import localcontext

import blind
import check_tables as c
from check_tables import ROOT, digest, need

REV = "35c37c01497944b27248e1d8a7b65658a1c7cd6a"
E = "06_实验与结果/replication/E010/"
R = "06_实验与结果/records/E010/"
A = "05_算法代码/identifiability_blind/"
RAW = "a256a5dc2160682aea8528e5c1184a7d0636b71966e766e78ff5abe69a050246"
BLIND = "d0c0e8abf9d23e66b9d7ceb1f0f9a7468b040bdb17fe59ae4ce9a26249af6be4"
LOCAL = ("replay.py", "source.py", "archive.py", "predict.py", "sources.json", "AMENDMENT.md", "PROTOCOL.md")
NUMBERS = ("min_flat_gap_m", "phase_shift_m", "control_shift_m", "min_strong", "max_abs_weak",
           "worst_pit_increase_m")
HASHED = {}


def read(path):
    need(path.startswith((A, E, R)) and ".." not in path, "path outside review")
    raw = subprocess.check_output(["git", "--no-replace-objects", "show", "--no-textconv",
                                   "--no-ext-diff", REV + ":" + path], cwd=ROOT)
    HASHED[path] = digest(raw)
    return raw


def items(raw):
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8")), strict=True)
    need(len(reader.fieldnames) == len(set(reader.fieldnames)), "duplicate field")
    for row in reader:
        need(None not in row and None not in row.values(), "bad width")
        yield row


class Bytes:
    """Expose the verified in-memory bytes to the frozen table reader."""
    def __init__(self, raw):
        self.raw = raw

    def is_file(self):
        return True

    def is_symlink(self):
        return False

    def read_bytes(self):
        return self.raw


def raw_tables(meta, raw_summary):
    index = json.loads(read(E+"raw_tables/tables.json"))
    need(set(index) == {n+".csv" for n in c.HEADERS}, "raw tables")
    fragments = 0
    tables = {}
    for key, spec in index.items():
        name = key[:-4]
        head, body = None, []
        for i, part in enumerate(spec["parts"], 1):
            part_name = f"{name}_{i:02}.csv"
            need(part_name == part["name"], "fragment name")
            raw = read(E+"raw_tables/"+part_name)
            need(digest(raw) == part["sha256"], "fragment digest")
            h, sep, values = raw.partition(b"\n")
            if head is None:
                head = h
            need(h == head and sep and values.count(b"\n") == part["rows"], "fragment structure")
            body.append(values)
            fragments += 1
        joined = head + b"\n" + b"".join(body)
        need(digest(joined) == spec["sha256"] == raw_summary["table_sha256"][key]
             == meta["tables"][name]["sha256"], "original table digest")
        tab, info = c.table(Bytes(joined), name)
        need(info["rows"] == spec["rows"] == raw_summary["counts"][name], "row binding")
        tables[name] = tab
    return tables, fragments


def npy64(shape, *numbers):
    # NPY v1 little endian C-order header and payload. No images reconstructed.
    header = ("{'descr': '<f8', 'fortran_order': False, 'shape': " + repr(shape) + ", }").encode("ascii")
    header += b" "*(64-(11+len(header)) % 64)+b"\n"
    return digest(b"\x93NUMPY\x01\x00"+struct.pack("<H", len(header))+header+
                  struct.pack("<"+"d"*len(numbers), *numbers))


def geometry(inputs, t):
    # Freeze the first comparison machine's binary64 trig evaluations for portable serialization.
    rays = {"0": (.2867453857588079, 0.), "37": (.2290050474091933, .17256768096918002),
            "90": (1.7558090941989858e-17, .2867453857588079)}
    slope_id = {}
    for angle, (x, y) in rays.items():
        r = math.radians(int(angle))
        tangent = math.tan(math.radians(16))
        need(max(abs(x-tangent*math.cos(r)), abs(y-tangent*math.sin(r))) < 1e-15, "nominal slopes")
        slope_id[angle] = npy64((2, 2), x, y, -x, -y)
    spacing = npy64((), 1.5)
    count = Counter()
    for row in t["physical"].values():
        for side in ("flat_id", "pit_id"):
            values = inputs[row[side]]
            angle = row["angle_deg"]
            need(values["slopes"] == slope_id[angle] and values["spacing_m"] == spacing, "geometry digest")
            count[angle] += 1
    return dict(slopes_and_spacing=dict(count), nominal_slopes=rays)


def release(seal):
    meta = seal["checks"]
    for n in ("draw.json", "input.json", "prediction.json", "prediction.sha256"):
        need(read(E+n) == c.show(E+n), "prejudgment snapshot differs")
    seed = bytes.fromhex(read(E+"seed.hex").decode("ascii"))
    need(len(seed) == 32 and digest(seed) == meta["master_commitment"], "draw mismatch")
    payload = read(E+"raw_summary.json")
    need(digest(payload) == RAW, "raw pin")
    raw = json.loads(payload)
    job = json.loads(read(E+"prediction.json"))["job"]
    local = {n: digest(read(A+n).replace(b"\r\n", b"\n")) for n in LOCAL}
    pinned = job["sources_sha256_lf"]
    need(all(pinned[n] == local[n] for n in LOCAL if n not in ("replay.py", "source.py")), "code hash")
    expected = dict(schema=job["schema"], mode="formal", seeds=96, groups=864,
                    runtime=job["runtime"], input_sha256=c.PINS["input.json"],
                    prediction_sha256=c.PINS["prediction.json"], counts=c.SIZES,
                    replay_sha256_lf={k:local[k] for k in ("replay.py", "source.py")},
                    table_sha256={n+".csv":v["sha256"] for n,v in meta["tables"].items()})
    need(raw == expected, "raw summary metadata")
    t, fragments = raw_tables(meta, raw)
    arrays, files, _ = c.registry()
    seeds, _, identity = c.align(t, arrays, files)
    need(identity == meta["identity"], "anonymous grouping")
    with localcontext() as ctx:
        ctx.prec = 80
        stats, ballots = blind.votes(t, seeds)
    need(json.loads(json.dumps(stats)) == {k:seal[k] for k in stats}, "reconstructed decisions")
    blind_strata = blind.strata(t)
    for n, records in (("phase.csv", ballots), ("strata.csv", blind_strata)):
        content = blind.csv_bytes(records)
        need(digest(content) == seal["output_sha256"][n] and
             (ROOT/n).read_bytes() == content, "sealed " + n)
    return seeds, t, blind_strata, dict(
        fragments=fragments, tables=len(t), total_rows=sum(map(len, t.values())),
        matching_pre_score_objects=4, master_commitment_matches=True, raw_summary_identical=True,
        local_source_bindings=len(local), geometry=geometry(arrays, t), identity=identity)


class Audit:
    def __init__(self):
        self.totals = defaultdict(lambda: dict(fields=0, floating=0, max_abs=0., exact=0))

    def check(self, group, value, expected, label="", csv_text=False):
        if isinstance(expected, dict):
            need(type(value) is dict and expected.keys() == value.keys(), "keys "+label)
            for k in expected:
                self.check(group, value[k], expected[k], label+"/"+k, csv_text)
            return
        if csv_text:
            if type(expected) is bool:
                need(value in ("True", "False"), label)
                value = value == "True"
            else:
                value = type(expected)(value)
        need(type(value) is type(expected), label+" type")
        s = self.totals[group]
        s["fields"] += 1
        s["exact"] += expected == value
        if type(expected) is float:
            s["floating"] += 1
            s["max_abs"] = max(s["max_abs"], abs(value-expected))
            strict = label.endswith(("/holm_p", "/one_sided_p"))
            need(value == expected if strict else math.isclose(value, expected, rel_tol=1e-12, abs_tol=1e-12),
                 (label, value, expected))
        else:
            need(value == expected, (label, value, expected))


def stats(d):
    return {target: d[src] for src, target in (("minimum","low"), ("maximum","high"),
                                                ("mean","mean"), ("median","median"))}


def per_seed(t, seeds, audit, cast=None):
    values = []
    actual = list(items(read(R+"trials.csv")))
    for s, row in zip(seeds, actual, strict=True):
        vote, delta, diag = (blind.decisions(t, s) if cast is None else blind.decisions(t, s, cast))
        measures = (min(diag["H1_difference_m_"+a] for a in c.ANGLES),
                    diag["phase_125_875_m"], diag["phase_500_1500_m"],
                    min(diag["H3_strong_"+a] for a in c.ANGLES),
                    max(abs(diag["H3_weak_"+a]) for a in c.ANGLES), max(delta.values()))
        model = dict(zip(NUMBERS, map(float, measures), strict=True))
        values.append(model)
        record = dict(seed=s, **model, **{h:vote[h] for h in blind.TESTS},
                      **{"pit_"+a+"_"+i:float(v) for (a,i),v in delta.items()})
        audit.check("trials", row, record, s, True)
    return {field:stats(blind.stats(q[field] for q in values)) for field in NUMBERS}


def summary(t, seeds, seal, audit):
    hypotheses = {h:dict(n=d["n"], success=d["success"], one_sided_p=d["p"],
                          holm_p=d["adjusted"], passed=d["reject"], simultaneous_lower=d["simultaneous_lower"])
                  for h,d in seal["hypotheses"].items()}
    cells = {"pit_"+k:dict(worse=v["worse"], **stats(v["difference_m"])) for k,v in seal["H4"]["cells"].items()}
    model = dict(study="E010", mode="formal", n=96, raw_sha256=RAW, input_sha256=c.PINS["input.json"],
                 prediction_sha256=c.PINS["prediction.json"], decide_sha256=digest(read(E+"decide.py")),
                 tests=hypotheses, contrasts=cells, checks=per_seed(t, seeds, audit))
    official = json.loads(read(R+"summary.json"))
    need(official.keys() == model.keys(), "summary keys")
    for k, v in model.items():
        group = "summary_"+k if k in ("checks","contrasts","tests") else "summary_identity"
        audit.check(group, official[k], v, k)


def binary_recheck(t, seeds):
    """Explain decimal-vs-binary residuals without changing the frozen decisions."""
    audit = Audit()
    descriptive = per_seed(t, seeds, audit, float)
    actual = json.loads(read(R+"summary.json"))
    contrasts = defaultdict(list)
    for s in seeds:
        _, differences, _ = blind.decisions(t, s, float)
        for (a, i), delta in differences.items():
            contrasts["pit_"+a+"_"+i].append(delta)
    derived = {k:dict(worse=sum(x > 0 for x in v), **stats(blind.stats(v))) for k,v in contrasts.items()}
    need(actual["contrasts"] == derived and descriptive == actual["checks"], "binary aggregate explanation")
    info = audit.totals["trials"]
    need(info["exact"] == info["fields"], "binary row explanation")


def layers(t, blind_strata, audit):
    expected = {}
    for r in blind_strata:
        source, metric = r["source"], r["metric"]
        start = r["init"]
        if source == "pairs" and metric in ("plane_centered_rms_m", "pit_mae_m", "mean_mae_m",
                                            "response", "diff_depth_m"):
            name = "flat_centered_rms_m" if metric == "plane_centered_rms_m" else metric
        elif source == "signed_initial":
            name, start = metric.replace("_half_span_rms_m", "_span_m"), "zero"
        else:
            continue
        key = r["angle_deg"],r["kind"],start,r["method"],name
        need(key not in expected, "blind stratum duplicate")
        expected[key] = stats(r)
    direct = len(expected)
    extra = defaultdict(list)
    for (_, a, kind, m, start), r in t["pairs"].items():
        # Additional descriptive field not part of the original R039 outputs.
        extra[a,kind,start,m,"depth_diff_error_m"].append(
            abs(float(r["diff_depth_m"])-float(r["true_diff_depth_m"])))
    need(all(len(v) == 96 for v in extra.values()), "depth denominator")
    expected.update({k:stats(blind.stats(v)) for k,v in extra.items()})
    keys = ("angle_deg", "kind", "init", "method", "metric")
    for row in items(read(R+"strata.csv")):
        k = tuple(row[field] for field in keys)
        need(k in expected, "duplicate or unknown stratum")
        value = dict(zip(keys, k, strict=True), **expected.pop(k))
        audit.check("strata_depth" if k in extra else "strata_blind", row, value, "/".join(k), True)
    need(not expected, "missing stratum")
    return dict(matched_sealed_rows=direct, additional_depth_error_rows=len(extra))


def run():
    sealed = (ROOT/"result.json").read_bytes()
    need(digest(sealed) == BLIND, "sealed summary changed")
    seal = json.loads(sealed)
    seeds, t, strata, binding = release(seal)
    audit = Audit()
    summary(t, seeds, seal, audit)
    binary_recheck(t, seeds)
    layer_info = layers(t, strata, audit)
    # Distinguishable is a raw diagnostic, not the decision flag for H2.
    diff = 0
    for r in t["phase_contrasts"].values():
        z = float(r["integer_shift_rms_m"])
        flag = float(r["max_noninteger_rms_m"]) > max(.00001, 10*z)
        need(str(flag) == r["distinguishable"], "phase marker")
        diff += flag != (float(r["rms_125_875_m"]) > max(.0001, 10*z))
    return dict(sealed="289d5815231282fc7bea0c69b5c96df79011758c", public=REV, original_revision=c.REV,
                original_result_sha256=BLIND, fingerprints=HASHED, binding=binding, strata=layer_info,
                phase_marker_disagreements=diff, metrics=audit.totals)


if __name__ == "__main__":
    result = run()
    blob = (json.dumps(result, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()
    dest = ROOT/"comparison.json"
    if sys.argv[1:] == ["--create"]:
        with dest.open("xb") as stream:
            stream.write(blob)
    else:
        need(not sys.argv[1:], "expected --create or no arguments")
    need(dest.read_bytes() == blob, "comparison changed")
    print(digest(blob), json.dumps(result["metrics"], sort_keys=True))
