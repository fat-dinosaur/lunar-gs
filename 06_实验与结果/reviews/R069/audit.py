"""R069. Offline, synthetic only. No provision for user paths, grants or product inputs."""
from collections import Counter
from copy import deepcopy
import csv
from io import StringIO
import json
import os
from pathlib import Path
import struct
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE/"evidence.json"
ALGO = "05_算法代码/"
DATA = "04_月球数据/"
DOC = "06_实验与结果/protocols/"
STAGE = ALGO+"aperture_stage/"
IMAGE = ALGO+"aperture_image/"


def restricted(event, args):
    if event != "open" or not isinstance(args[0], (str, bytes)):
        return
    path = Path(os.fsdecode(args[0])).absolute()
    if path.is_relative_to(ROOT):
        if path.is_relative_to(ROOT/"local") or path.suffix.lower() not in {".py", ".json", ".md", ".pyc"}:
            raise PermissionError("outside the R069 review corpus")
        if path != OUT and args[2] & (os.O_CREAT | os.O_RDWR | os.O_WRONLY):
            raise PermissionError("read only")


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--write"]) or not sys.flags.isolated or not sys.dont_write_bytecode:
        raise SystemExit("run with -I -B [-X utf8] audit.py [--write]")
    sys.addaudithook(restricted)
    for var in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "BLIS"):
        os.environ[var+"_NUM_THREADS"] = "1"
    sys.path[:0] = [str(HERE), *(str(ROOT/d) for d in (DATA, ALGO, IMAGE, STAGE))]

import geometry
from bridge import check, compact, eligibility, reconcile, band
from aperture_delivery import chain, gate, source, preflight, synthetic
import prediction_stage as stage
import contract as c
import observables as obs
from test_gate import artificial_report
from test_image import artificial_job


def refused(fn, reason):
    try:
        fn()
    except ValueError as exc:
        if reason not in str(exc):
            raise
        return str(exc)
    raise AssertionError("unexpected acceptance "+reason)


def public(name):
    check(name.startswith((DATA, ALGO, DOC)) and ".." not in name and "\\" not in name
          and name.endswith((".py", ".md", ".json")), "public paths")
    return (ROOT/name).read_bytes().replace(b"\r\n", b"\n")


def sources():
    stage.ready()
    pins = stage.PINS
    old = json.loads(public(ALGO+"eimmart_stage/whitelist.json"))
    check(all(pins[k] == old[k] for k in ("inputs", "objects", "ancestry")), "input pins")
    shared = {k: v for k, v in old["fixed"].items() if not k.startswith(ALGO+"eimmart_image/")}
    history = ALGO+"eimmart_stage/history.py"
    check(pins["fixed"] == shared | {history: c.sha(public(history))}, "fixed")
    check((len(stage.inventory()), len(pins["fixed"]), len(pins["inputs"])) == (88, 70, 28), "size")
    for k, h in (pins["fixed"] | pins["engine"]).items():
        if k.endswith(".py") or k.startswith(stage.ENGINE):
            check(c.sha(public(k)) == h, k)
    for k, h in source.HORIZONTAL.items():
        check(pins["fixed"][DATA+"eimmart_region/"+k] == h, "beam or edge pin")
    window = pins["fixed"][DATA+"eimmart_orbit/station_windows.csv"]
    check(('WINDOWS_SHA = "'+window+'"') in public(ALGO+"eimmart_blind/seals.py").decode(), "station pin")
    for name in (STAGE+"sensor.py", IMAGE+"delivery.py", IMAGE+"observables.py"):
        older = public(name.replace("aperture_", "eimmart_"))
        check(public(name) == older.replace(b"E020", b"E022").replace(b'"eimmart_image"', b'"aperture_image"'),
              "numerical source drift "+name)
    check(c.sha(public(c.PROTOCOL)) == c.PROTOCOL_CANONICAL and
          json.loads(public(c.PROTOCOL)) == json.loads(public(DOC+"E020.json")) | dict(id="E022"),
          "machine protocol")
    note = DOC+"E022_实施.md"
    check("14、24、22、27、31" in public(note).decode(), "erratum")
    names = set(gate.FROZEN)
    for folder, n in ((gate.OLD, 23), (gate.ENGINE, 30)):
        for name, count in (("sources.json", n), ("camera_sources.json", 10)):
            doc = json.loads(public(folder+name))
            check(len(doc["sha256_lf"]) == count, "solver manifest")
            names.update(doc["sha256_lf"])
            names.update(doc.get("upstream_sha256_lf", {}))
    files = {k: public(k) for k in names}
    check(len(files) == 51 and set(files)-set(stage.inventory()) == {note}, "source overlap")
    lock = gate.source_lock(files)
    offsets = json.loads(public(DATA+"eimmart_rdr/format.json"))["one_based_fields"]
    fields = dict(MET_SECONDS=1, SUBSECONDS=5, OFFNADIR_ANGLE=241)
    for i in range(1, 6):
        for name, offset in (("LONGITUDE", 1), ("LATITUDE", 5), ("SHOT_FLAG", 37)):
            fields[f"{name}_{i}"] = 40*i + offset
    check(offsets == fields, "format")
    return files, dict(public_engine_files_sha256=lock, engine_files=len(files), station_windows_sha256=window,
                       centers_sha256=pins["fixed"][DATA+"eimmart_region/centers.csv"],
                       protocol_sha256=c.PROTOCOL_CANONICAL, erratum_sha256=c.sha(public(note)),
                       asset_list_sha256=c.sha(c.encode(pins["inputs"])), assets=len(pins["inputs"]),
                       prediction_names=len(stage.inventory()), horizontal_offsets_checked=len(fields))


def candidate_substitute(cases, blocks):
    # Artificial latitude fixture only. Candidate counts and bands are prescribed, never inferred.
    pool = {case["window"]: 23.70+.21*(case["band"]-1) for case in cases}
    extra = [k for k in blocks if int(k.split("-")[0]) in gate.POOL and k not in pool]
    extra = extra[::2]+extra[1::2]
    for j, n in enumerate((14, 24, 22, 27, 31)):
        for _ in range(n-2):
            pool[extra.pop(0)] = 23.70+.21*j
    check(list(map(band, (23.59, 23.80, 24.01, 24.22, 24.43))) == [1, 2, 3, 4, 5], "bands")
    refused(lambda: band(24.64), "latitude")
    return pool


def example(ten, blocks):
    report = artificial_report(ten=ten)
    reg = synthetic.registration(blocks)
    first = reg["cases"][0]
    first.update(new=deepcopy(first["old"]), gain6=0, gain10=0, loss6=0, loss10=0)
    if not ten:
        reg["scope"] = "six"
        reg["cases"][1]["new"]["support10"] = False
    job = artificial_job()
    summary = c.sha(c.encode(report))
    job["authorization"]["summary_sha256"] = summary
    job["gate"] = dict(summary_sha256=summary, prediction_sha256=report["prediction_sha256"])
    job["eligibility"] = stage.passage(dict(**job["gate"], summary=stage.SUMMARY), report)
    check(job["eligibility"] == dict(common6=True, common=ten), "gate")
    return report, reg, job


def rows(tables):
    return {name.removesuffix(".csv"): list(csv.DictReader(StringIO(raw.decode("ascii"))))
            for name, raw in tables.items()}


def artificial():
    tables, blocks, values = synthetic.fixture()
    # Move one local id ahead of a smaller id in BOTH artificial tables, retaining chronology.
    for k in ("spots.csv", "matches.csv"):
        lines = tables[k].splitlines(keepends=True)
        lines[1], lines[2] = lines[2], lines[1]
        tables[k] = b"".join(lines)
    values[0], values[1] = values[1], values[0]
    data = rows(tables)
    header = data["archive"][0]
    name = header["window"]
    packet = bytearray(blocks[name])
    for index, new in ((2, -1), (3, 0)):
        struct.pack_into("<i", packet, 48+40*index, new)
        values[index] = new
    blocks[name] = bytes(packet)
    tables["archive.csv"] = tables["archive.csv"].replace(header["sha256"].encode(),
                                                       c.sha(blocks[name]).encode())
    return tables, blocks, values


def prepare(files, tables, blocks):
    manifest, events, ledgers = synthetic.artificial_ledger(tables)
    journal = b"".join(json.dumps(e).encode()+b"\n" for e in events)
    inventory = {k+".bin": len(v) for k, v in blocks.items()}
    hashes = {k: c.sha(v) for k, v in tables.items()}
    # Only substitute synthetic input commitments, restored immediately. Never use real ledgers.
    with patch.dict(source.CUSTODY, {k: hashes[k] for k in source.CUSTODY}), \
         patch.dict(source.HORIZONTAL, {k: hashes[k] for k in source.HORIZONTAL}), \
         patch.object(preflight, "PLAN", c.sha(manifest)), patch.object(preflight, "LEDGERS", ledgers):
        prepared = chain.prereg(preflight.expected_prereg(), tables, inventory, journal=journal,
                                manifest=manifest, files=files)
    return prepared


def catalog(data):
    counts = Counter((r["window"], r["kind"]) for r in data["edges"])
    centers = [dict(window=w, orbit=r["orbit"], frames=w.split("-")[-1], lon_e="355", lat_n="-12",
                    same=counts[w, "same"], cross=counts[w, "cross"])
               for r in data["archive"] for w in [r["window"]]]
    fake = dict(**data, centers=centers)
    obs.catalog.cache_clear()
    try:
        with patch.object(obs, "_rows", side_effect=lambda name: iter(fake[name])):
            sites, points, edges = obs.catalog()
    finally:
        obs.catalog.cache_clear()
    support_contract(sites)
    ids = [k for station in sites.values() for k in station["point_keys"]]
    check(ids == [x["local_id"] for x in data["spots"]] and ids != sorted(ids), "local key order")
    check(all(k != m["key"] and k == m["local_id"] for k, m in zip(ids, data["matches"], strict=True)),
          "physical record vs local id")
    check(len(points) == 364 and sum(map(len, edges.values())) == 5648, "horizontal join")
    return ids


def support_contract(sites):
    from eimmart_orbit import support
    import predict_track
    from test_image import sensor

    fake = []
    for s in sites.values():
        row = dict(site=s["site"], orbit=str(s["orbit"]), utc_first="1901-01-01T00:00:00",
                   utc_last="1901-01-01T00:00:01", lon_e_deg=str(s["lon_E"]), lat_n_deg=str(s["lat_N"]),
                   windows_64_m="[[-1000,2000]]", stable_64="1", interpolated="checked")
        for name in ("center", "box"):
            row[name+"_mask_64"] = "".join(str(int(-1000 <= h <= 2000)) for h in range(-11000,11001,250))
            row[name+"_n_64"] = "13"
            row[name+"_zero_64"] = "1"
        fake.append(row)

    def stream(items):
        f = StringIO()
        writer = csv.DictWriter(f, fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)
        f.seek(0)
        return f

    body = "\n".join("|".join(x[k] for k in support.CENTER_KEYS) for x in fake).encode()
    with patch.object(support, "ORDER", c.sha(body)):
        windows = support.read_windows(stream(fake))
        refused(lambda: support.read_windows(stream(fake[::-1])), "wrong E020 station order")
    check(list(sites) == list(windows) and all(
        predict_track.approved_bounds(site, windows[name]) == [[-1000., 2000.]]
        for name, site in sites.items()), "window order")
    first, second = list(sites)[:2]
    refused(lambda: predict_track.approved_bounds(sites[first], windows[second]), "wrong camera window")
    refused(lambda: predict_track.approved_bounds(sites[first] | dict(lat_N=12.), windows[first]),
            "wrong camera window")
    # Internal consistency alone cannot tie a zero-height projection to its physical station.
    info = sensor()
    predict_track.validate_sensor(info)
    info["actual_line0"][0] += 1
    refused(lambda: predict_track.validate_sensor(info), "unregistered crop")
    info["line0"][0] += 1
    info["zero_height"][c.PIDS[0]]["line"] += 1
    predict_track.validate_sensor(info)


def reviews(target):
    # Exercise the pure reference checks. These mock records are never persisted.
    ref = dict(trial="E022", target_sha256=target["target_sha256"])
    review = dict(**ref, review_contract_sha256=target["review_contract_sha256"],
                  report_sha256="9"*64, windows=364, accepted=True)
    ref["packet_set_sha256"] = target["packet_set_sha256"]
    approval = dict(**ref, review_sha256=compact(review), authorized="one_fixed_relative_delivery")
    claim = dict(**ref, approval_sha256=compact(approval), consumed=True)
    return dict(review=review, approval=approval, claim=claim,
                approval_sha256=compact(approval), claim_sha256=compact(claim))


def exercise(prep, blocks, ids, mask, ten):
    report, reg, job = example(ten, blocks)
    target = prep.target(mask, reg)
    pool = candidate_substitute(reg["cases"], blocks)
    pins = {k: v for k, v in reg.items() if k.endswith("_sha256")}
    pins.update(job_sha256=c.sha(c.encode(job)), paired_sha256=compact(reg["cases"]), scope=reg["scope"],
                packet_set_sha256=prep.packet_set_sha256, preflight_sha256=prep.preflight_sha256,
                engine_files_sha256=prep._engine, eligible_count=sum(mask.values()),
                eligible_sha256=eligibility(ids, mask))

    def compare(r):
        return reconcile(report, job, r, prep.target(mask, r), reviewed=pins, pool=pool)

    check(compare(reg) == job["eligibility"], "unexpected domains")
    result = dict(scope=reg["scope"], eligible=job["eligibility"], denied={})
    denied = result["denied"]

    def challenge(name, mutate, error):
        candidate = deepcopy(reg)
        mutate(candidate["cases"])
        denied[name] = refused(lambda: compare(candidate), error)

    challenge("repeated", lambda x: x[1].update(window=x[0]["window"]), "window_reuse")
    challenge("chosen", lambda x: x[2]["old"].update(chosen=x[2]["old"]["chosen"] | dict(peak=4)),
              "pair_chosen")
    challenge("status", lambda x: x[3]["new"].update(status="failed"), "rejected_maps")
    challenge("dangerous", lambda x: x[4]["old"].update(error_px=4.000001), "dangerous_peak")
    challenge("loss", lambda x: x[4].update(loss6=0), "mask_account")
    challenge("group", lambda x: x[1].update(group="b"), "group")
    def reorder(x):
        x[2], x[3] = x[3], x[2]

    challenge("different_pair_order", reorder, "other_cases")

    def bands(cases):
        cases[0]["band"], cases[1]["band"] = cases[1]["band"], cases[0]["band"]

    challenge("wrong_band", bands, "band_mismatch")
    denied["other_prediction"] = refused(lambda: compare(reg | dict(prediction_sha256="8"*64)), "registration")
    denied["other_gate"] = refused(lambda: compare(reg | dict(gate_sha256="8"*64)), "registration")
    bad = report | dict(dangerous=1)
    denied["stage_danger"] = refused(lambda: stage.passage(dict(**job["gate"], summary=stage.SUMMARY), bad),
                                     "wrong count")
    denied["old_grant"] = refused(lambda: c.verify_job(job | dict(authorization=job["authorization"] |
                                        dict(id="E020"))), "mismatched")
    if not ten:
        denied["promotion"] = refused(lambda: compare(reg | dict(scope="ten")), "ten_gate")
        other = synthetic.registration(blocks)
        bands(other["cases"])
        result["unlinked_other_admitted_ten"] = prep.target(mask, other)["admission"]["ten_passed"]
        check(result["unlinked_other_admitted_ten"], "expected counterexample")
        denied["cross_batch"] = refused(lambda: compare(other), "domain_mismatch")
    docs = reviews(target)
    bad_docs = deepcopy(docs)
    bad_docs["approval"]["trial"] = "E020"
    denied["wrong_trial"] = refused(lambda: chain.links(target, **bad_docs), "wrong_observation")
    swapped = dict(mask)
    swapped[ids[0]], swapped[ids[1]] = mask[ids[1]], mask[ids[0]]
    check(prep.target(swapped, reg)["eligible_count"] == target["eligible_count"], "mask count")
    denied["swapped"] = refused(lambda: chain.links(prep.target(swapped, reg), **docs), "wrong_observation")
    check(eligibility(ids[::-1], mask) != target["eligible_sha256"], "sort changes mask hash")
    ready = prep.bind(mask, reg, **docs)
    denied["rebind"] = refused(lambda: prep.bind(mask, reg, **docs), "already_bound")
    if not ten:
        denied["swapped_after_bind"] = refused(lambda: ready.extract(blocks, swapped), "changed_mask")
        output = None
    else:
        output = ready.extract(dict(reversed(blocks.items())), mask)
    denied["reuse"] = refused(lambda: ready.extract(blocks, mask), "unbound_or_spent")
    return output, result


def offsets(prepared, ids, mask, blocks):
    # Isolate horizontal checks after hypothetical transport checks; alter only invented bytes.
    roster = prepared._roster
    _, seal = chain.frozen_mask(roster, mask)
    w = roster.windows[0][0]
    failures = {}
    for offset, field in ((4, "clock_identity"), (80, "position_identity"), (116, "quality_identity")):
        raw = bytearray(blocks[w])
        raw[offset] ^= 1
        other = dict(blocks, **{w: bytes(raw)})
        windows = ((w, len(raw), c.sha(raw)), *roster.windows[1:])
        altered = source._Roster(windows, roster.points, roster.edges, "artificial")
        from aperture_delivery.delivery import _Bound
        request = _Bound(altered, seal, "a"*64)
        check(roster.points[0].local_id == ids[0] and not mask[ids[0]] and roster.points[0].slot == 2,
              "test must use excluded slot")
        failures[str(offset)] = refused(lambda: request.extract(other, mask), field)
    return failures


def trial(files):
    tables, blocks, values = artificial()
    data = rows(tables)
    ids = catalog(data)
    mask = {k: k != ids[0] for k in reversed(ids)}
    prep = prepare(files, tables, blocks)
    changed = offsets(prep, ids, mask, blocks)
    _, six = exercise(prep, blocks, ids, mask, False)
    out, ten = exercise(prepare(files, tables, blocks), blocks, ids, mask, True)
    anchors, truth, measured = {}, {}, {}
    reasons = Counter()
    for point, code, got in zip(data["spots"], values, out, strict=True):
        k, w = point["local_id"], point["window"]
        truth[k] = code
        reason = ("prediction_missing" if not mask[k] else "radius_missing" if code == -1
                  else "radius_nonpositive" if code <= 0 else "")
        relative = None if reason else code-anchors.setdefault(w, code)
        check(got == dict(window=w, local_id=k, reason=reason, relative_mm=relative)
              and type(got["relative_mm"]) is type(relative), "relative output")
        measured[k] = relative
        reasons[reason or "valid"] += 1
    counts, valid = Counter(), Counter()
    for edge in data["edges"]:
        k, a, b = (edge[field] for field in ("kind", "a", "b"))
        counts[k] += 1
        if measured[a] is not None and measured[b] is not None:
            valid[k] += 1
            check(measured[b]-measured[a] == truth[b]-truth[a], "B-A")
    check(len(anchors) == 364 and counts == dict(same=5648, cross=8179), "edge inventory")
    return dict(windows=len(anchors), frames=len({r["clock_key"].rsplit("/", 1)[0] for r in data["spots"]}),
                spots=len(out), reasons=dict(reasons), all_edges=dict(counts), valid_edges=dict(valid),
                synthetic_frame_ms=150000000*1000/2**32, changed_bytes_denied=changed,
                artificial_six=six, artificial_ten=ten)


def main():
    files, pins = sources()
    result = dict(baseline="c8a0105", plan="2f299b0", scope="synthetic only; no actual admission",
                  public=pins, geometry=geometry.verify(), delivery=trial(files))
    raw = c.encode(result)
    if sys.argv[1:]:
        with OUT.open("xb") as stream:
            stream.write(raw)
    check(OUT.read_bytes() == raw, "evidence drift")
    print("R069 synthetic OK", c.sha(raw))


if __name__ == "__main__":
    main()
