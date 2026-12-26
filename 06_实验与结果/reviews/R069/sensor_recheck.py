"""R069 owner-only read-only recheck. Run from an already issued E022 isolated image job."""
import argparse
import ast
from contextlib import ExitStack
import csv
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import sys

IDS = ("M1098408548RC", "M1098422839RC")
W, H, N, FIRST, END = 5064, 52224, 400, 24, 5024
SCALE = 3.05185094759972e-5
FRAME = "MOON_ME_DE421"
R = 1737400.
JOB = ("local", "external", "E022", "image_run")
STAGE = "05_算法代码/aperture_stage/"
IMAGE = "05_算法代码/aperture_image/"
DATA = "04_月球数据/"
PROTOCOL = "06_实验与结果/protocols/E022.json"
PROTOCOL_SHA = "7efe2ffbcc5785b95712a94ae094f09c54fae246785adfd22ff5f6f7d707a02f"
PIN_SHA = "61b80087e43b802db4e6e161a7b575a9afb0a7c0c2fc6f91155c68c817d53dd3"
PRODUCTS = DATA+"eimmart_images/products.json"


def need(ok, why):
    if not ok:
        raise ValueError(why)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(value):
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)+"\n").encode()


def pin(s):
    need(type(s) is str and re.fullmatch(r"[a-f0-9]{64}", s), "expected external SHA-256")
    return s


def readonly(event, args):
    if event == "open" and args[2] & (os.O_RDWR | os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
        raise PermissionError("R069 read-only")
    if event in {"os.remove", "os.rename", "os.rmdir", "os.mkdir", "os.link", "os.symlink", "os.truncate",
                 "os.chmod", "os.utime", "subprocess.Popen", "os.system", "socket.connect", "urllib.Request"}:
        raise PermissionError("R069 offline read-only")


def safe(path):
    for p in (path, *path.parents):
        st = p.lstat()
        need(not (getattr(st, "st_file_attributes", 0) & 0x400) and not p.is_symlink()
             and (p.is_dir() or (p.is_file() and st.st_nlink == 1)), "unsafe path")
    return path


def bootstrap(root, job_sha, freeze):
    """Authenticate job before importing any code from it. No probe of asset contents."""
    need(root.parts[-4:] == JOB and safe(root) == root, "issued E022 job cwd required")
    pin(job_sha)
    pin(freeze)
    path = safe(root/"job.json")
    need(path.stat().st_size < 2_000_000, "job size")
    raw = path.read_bytes()
    need(sha(raw) == job_sha, "job pin")
    job = json.loads(raw)
    grant = dict(id="E022", scope="image_run", approved=True, protocol_sha256=PROTOCOL_SHA,
                 summary_sha256=pin(job["gate"]["summary_sha256"]))
    need(encode(job) == raw and job["schema"] == "E022.image-only.1"
         and job["freeze_sha256"] == freeze and encode(job["authorization"]) == encode(grant)
         and job["eligibility"]["common6"] is True and job["prediction"][PROTOCOL] == PROTOCOL_SHA,
         "unapproved E022 job")
    for key in (STAGE+"prediction_stage.py", IMAGE+"contract.py", STAGE+"whitelist.json"):
        digest = sha(safe(root/key).read_bytes())
        need(digest == job["prediction"][key] and (not key.endswith(".json") or digest == PIN_SHA),
             "bootstrap source")
    sys.path[:0] = [str(root/STAGE), str(root/IMAGE)]
    import prediction_stage as stage
    need(stage.ROOT == root and stage.contract.HERE == root/IMAGE and stage.HERE == root/STAGE,
         "stage module")
    need(stage.check_stage(job_sha, for_prediction=False) == job, "stage")
    return stage, job


def header_checker(path):
    """Use only the exact pinned header function. Do not import the production sensor or load SPICE."""
    tree = ast.parse(path.read_bytes())
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_header"]
    need(len(tree.body) == 1, "header checker")
    ns = dict(PIDS=IDS, WIDTH=W, HEIGHT=H, VALID_MINIMUM=-32752, SCALE=SCALE,
              require=need, re=re, hashlib=hashlib)
    exec(compile(tree, "sensor.py", "exec"), ns)
    return ns["_header"]


def instant(value):
    when = datetime.fromisoformat(value)
    need(when.tzinfo is None or when.utcoffset() == timezone.utc.utcoffset(None), "UTC")
    return when.replace(tzinfo=timezone.utc)


def header(pid, raw, label, product, original):
    """Require stage compatibility and independently compare the E020 custody metadata."""
    need(len(raw) == W and label == raw and raw.rstrip().endswith(b"\nEND")
         and sha(raw) == product["header_sha256"], "attached/camera header")
    fields = {}
    unit_token = None
    for key, value in re.findall(r"^[ \t]*([A-Z0-9_:^]+)[ \t]*=[ \t]*([^\r\n]+)", raw.decode("ascii"), re.M):
        need(key not in fields, "duplicate keyword")
        if key == "UNIT":
            unit_token = value.strip()
        fields[key] = value.strip().strip('"')
    expected = dict(PDS_VERSION_ID="PDS3", RECORD_TYPE="FIXED_LENGTH", RECORD_BYTES="5064",
                    LABEL_RECORDS="1", FILE_RECORDS=str(1+2*H), PRODUCT_ID=pid, ORIGINAL_PRODUCT_ID=product["original_id"],
                    INSTRUMENT_ID="LROC", DATA_SET_ID="LRO-L-LROC-3-CDR-V1.0", FRAME_ID="RIGHT",
                    PRODUCT_TYPE="CDR", PRODUCT_VERSION_ID="v1.9", DATA_QUALITY_ID="0",
                    CROSSTRACK_SUMMING="1", LINES=str(H), LINE_SAMPLES=str(W),
                    SAMPLE_TYPE="LSB_INTEGER", SAMPLE_BITS="16", NULL="-32768", VALID_MINIMUM="-32752",
                    LINE_EXPOSURE_DURATION="0.422933 <ms>", ORBIT_NUMBER=str((14225, 14227)[IDS.index(pid)]))
    expected["^IMAGE"] = "2"
    timing = product["timing"]
    for k in ("LRO:SPACECRAFT_CLOCK_PREROLL_COUNT", "SPACECRAFT_CLOCK_START_COUNT",
              "SPACECRAFT_CLOCK_STOP_COUNT", "LRO:LINE_CODE", "LRO:LINE_EXPOSURE_CODE"):
        expected[k] = timing[k.split(":")[-1].lower()]
    for k, v in expected.items():
        need(fields.get(k) == v, "PDS3 "+k)
    for k, key in (("LRO:PREROLL_TIME", "preroll_time"), ("START_TIME", "start_date_time"),
                   ("STOP_TIME", "stop_date_time")):
        need(instant(fields[k]) == instant(timing[key]), "PDS3 "+k)
    need(float(fields["SCALING_FACTOR"]) == SCALE, "PDS3 SCALING_FACTOR")
    for k in ("OFFSET", "VALUE_OFFSET", "LINE_PREFIX_BYTES", "LINE_SUFFIX_BYTES"):
        need(Decimal(fields.get(k, "0")) == 0, "PDS3 nonzero "+k)
    declared = {k: fields[k] for k in ("UNIT", "UNITS", "SAMPLE_UNIT") if k in fields}
    # LROC EDR/CDR SIS 2.2 and 3.3. Keep the v1.9 inverse scale. See ERRATUM.md.
    if unit_token == '"Scaled I/F"':
        need(declared == {"UNIT": "Scaled I/F"} and
             Decimal(fields["SCALING_FACTOR"]) == Decimal("3.05185094759972e-05"),
             "ambiguous Scaled I/F label or scale")
    else:
        for unit in declared.values():
            need(unit.strip().upper() in ("I/F", "DIMENSIONLESS", "RADIANCE FACTOR", "1", "UNITLESS"),
                 "unresolved PDS3 units")
    original(pid, raw, product["header_sha256"])
    return dict(id=pid, header_sha256=sha(raw), explicit_offset="OFFSET" in fields,
                explicit_units=declared, bytes_read=W)


def headers(root, stage, job):
    rows = stage.checked(root/PRODUCTS, job["prediction"][PRODUCTS])
    need(tuple(r["id"] for r in rows) == IDS, "product order")
    original = header_checker(root/STAGE/"sensor.py")
    images, report = {}, []
    for pid, product in zip(IDS, rows, strict=True):
        img, lbl = f"local/eimmart_images/{pid}.IMG", f"local/eimmart_orbit/{pid}.lbl"
        path, label = safe(root/img), safe(root/lbl)
        need(label.stat().st_size == W and path.stat().st_size == product["bytes"] == W*(1+2*H)
             and job["assets"][img] == product["image_sha256"]
             and job["assets"][lbl] == product["header_sha256"], "image identity")
        with path.open("rb", buffering=0) as f:
            report.append(header(pid, f.read(W), label.read_bytes(), product, original))
        images[pid] = path
    return report, images


def strip(fp, top):
    """Independent row addressing. Hash exactly the C-contiguous binary32 array, including NaNs."""
    import numpy as np
    need(0 <= top <= H-N and np.little_endian, "strip extent or endianness")
    start = W+2*W*top
    need(fp.seek(start) == start, "seek")
    digest = hashlib.sha256(encode(["<f4", [N, W]]))
    count = 0
    for _ in range(N//40):
        block = fp.read(40*2*W)
        need(len(block) == 40*2*W, "short strip")
        valid = np.frombuffer(block, dtype="<i2").reshape(40, W)[:, FIRST:END]
        keep = valid >= -32752
        count += int(keep.sum())
        out = np.full((40, W), np.nan, dtype="<f4")
        science = valid.astype(np.float64)*SCALE
        science[~keep] = np.nan
        out[:, FIRST:END] = science
        digest.update(out.tobytes())
    return digest.hexdigest(), count


def projection(camera, pid, site, p):
    """Check a reprojection using the right detector collinearity equations at the physical line."""
    import numpy as np
    need((camera.pid, camera.frame, camera.id, camera.ns, camera.nl, camera.span, camera.bore,
          camera.f, camera.k, camera.pitch) ==
         (pid, "LRO_LROCNACR", -85610, W, H, (FIRST, END), 2496., 701.57, 1.83e-5, -.007), "right head")
    s, line = p["sample"], p["line"]
    need(p["inside"] is True and p["reason"] == "ok" and 23.5 <= s < 5023.5 and -.5 <= line < H-.5,
         "outside the science area")
    period = 4248361985/10**13
    need(abs(camera.period-period) < 1.e-17 and
         abs(camera.et(line)-(camera.preroll+(1024.5+line)*period)) <= 2.e-7, "line clock")
    lon, lat = math.radians(site["lon_E"]), math.radians(site["lat_N"])
    ground = R*np.array([math.cos(lon)*math.cos(lat), math.sin(lon)*math.cos(lat), math.sin(lat)])
    origin, rot = camera.pose(line)
    x, y, z = rot.T @ (ground-origin)
    yd = -.007*(s-2495.)
    # Brent's fractional line encounters finite ET precision. The receipt itself must match exactly.
    error = math.hypot(701.57*x/z, 701.57*y/z-yd/(1+1.83e-5*yd*yd))/.007
    need(z > 0 and ground @ (origin-ground) > 0 and error <= .002, "detector residual")
    return round(line)-200, error


def inspect(info, site, cams, project, streams):
    expected = project(cams, site["lon_E"], site["lat_N"], 0.)
    need(tuple(expected) == IDS and encode(expected) == encode(info["zero_height"]), "wrong projection")
    tops, counts, hashes, errors = [], [], [], []
    for pid in IDS:
        top, err = projection(cams[pid], pid, site, expected[pid])
        tops.append(top)
        errors.append(err)
    need(encode(info["line0"]) == encode(info["actual_line0"]) == encode(tops), "wrong crop")
    for pid, top in zip(IDS, tops, strict=True):
        digest, finite = strip(streams[pid], top)
        hashes.append(digest)
        counts.append(finite)
    need(encode(info) == encode(dict(zero_height=expected, line0=tops, actual_line0=tops,
                                     finite=counts, strip_sha256=hashes)), "strip identity")
    return max(errors)


def roster(root, job, support):
    def read(rel):
        raw = safe(root/rel).read_bytes()
        need(sha(raw) == job["prediction"][rel], "station pin")
        return io.StringIO(raw.decode("utf-8-sig"), newline="")

    windows = support.read_windows(read(DATA+"eimmart_orbit/station_windows.csv"))
    region = DATA+"eimmart_region/"
    sites = {}
    for i, row in enumerate(csv.DictReader(read(region+"centers.csv")), 1):
        name = row["window"]
        w = windows[name]
        need(name not in sites and w.site == name and int(row["orbit"]) == w.orbit and w.stable_64
             and w.interpolated == "checked" and abs(w.lon_e_deg-float(row["lon_e"])) < 1.e-9
             and abs(w.lat_n_deg-float(row["lat_n"])) < 1.e-9, "station mismatch")
        sites[name] = dict(key=f"{i:03}", site=name, orbit=w.orbit, frames=int(row["frames"]),
                           lon_E=float(row["lon_e"]), lat_N=float(row["lat_n"]), point_keys=[],
                           same_edges=int(row["same"]))
    for row in csv.DictReader(read(region+"spots.csv")):
        sites[row["window"]]["point_keys"].append(row["local_id"])
    need(len(sites) == 364 and list(sites) == list(windows) and len({s["orbit"] for s in sites.values()}) == 13
         and sum(s["frames"] for s in sites.values()) == 883 and sum(s["same_edges"] for s in sites.values()) == 5648
         and len({k for s in sites.values() for k in s["point_keys"]}) ==
         sum(len(s["point_keys"]) for s in sites.values()) == 3374, "station coverage")
    return list(sites.values())


def walk(sites, records, cams, project, streams, job_sha):
    ordered, maximum = [], 0.
    for index, site in enumerate(sites, 1):
        key = f"{index:03}"
        need(key == site["key"], "station index")
        try:
            raw, info = records(site)
            error = inspect(info, site, cams, project, streams)
        except Exception as exc:
            raise ValueError("failed at window "+key+" / "+str(exc)) from exc
        ordered.append([key, site["site"], sha(raw), sha(encode(info))])
        maximum = max(maximum, error)
    need(len(ordered) == len({r[1] for r in ordered}) == 364, "partial receipt audit")
    return dict(windows=364, projections=728, max_detector_residual_px=maximum,
                sensor_ledger_sha256=sha(encode([job_sha, ordered])))


def receipt(raw, site, job_sha, stage, sealed_sha=None):
    """Bind a canonical private receipt to the station and, if available, the public ledger."""
    need(sealed_sha is None or sha(raw) == pin(sealed_sha), "changed private receipt")
    r = stage.parse(raw)
    need(encode(r) == raw, "noncanonical receipt")
    c = stage.contract
    c.verify_receipt(r, c.binding(site, job_sha))
    return r["sensor"]


def receipts(root, stage, job, job_sha, prediction, images):
    c = stage.contract
    out = safe(root/"out")
    expected = set(c.KEYS) | ({"sealed"} if prediction else set())
    need({x.name for x in out.iterdir()} == expected, "incomplete or sealed output, check prediction pin")
    sealed = {}
    if prediction:
        manifest, _ = c.read_seal(out/"sealed", pin(prediction))
        need(manifest["job_sha256"] == job_sha and encode(manifest["job"]) == encode(job), "sealed job")
        sealed = {row["key"]: row["receipt_sha256"] for row in manifest["records"]}

    def records(site):
        key = site["key"]
        folder = safe(out/key)
        c.inventory(folder, c.MAP_FILES)
        path = safe(folder/"receipt.json")
        need(path.stat().st_size < 2_000_000, "oversize")
        raw = path.read_bytes()
        return raw, receipt(raw, site, job_sha, stage, sealed[key] if prediction else None)

    # Do not install/import the camera stack before complete job and asset validation.
    need(stage.check_stage(job_sha, for_prediction=True) == job, "changed assets")
    stage.prepare_sensor()
    package = root/"local/pkg/Lib/site-packages"
    sys.path[:0] = [str(package), str(root/DATA)]
    import spiceypy as sp
    from eimmart_orbit import runtime as rt, support
    need(Path(sp.__file__).resolve() == package/"spiceypy/__init__.py" and sp.__version__ == "8.4.0"
         and Path(rt.__file__).resolve() == root/DATA/"eimmart_orbit/runtime.py"
         and Path(support.__file__).resolve() == root/DATA/"eimmart_orbit/support.py"
         and (tuple(rt.PIDS), rt.FRAME, rt.R) == (IDS, FRAME, R), "camera stack")
    sites = roster(root, job, support)
    need(sp.ktotal("ALL") == 0, "dirty kernel pool")
    with ExitStack() as stack:
        cams = stack.enter_context(rt.pair(solution="grail", timing="pds3", bus="v02",
                                          head="v07", engine="cspice"))
        need((tuple(cams), cams.solution, cams.timing, cams.bus, cams.head, cams.engine, sp.ktotal("ALL"))
             == (IDS, "grail", "pds3", "v02", "v07", "cspice", 12), "unexpected kernels")
        streams = {k: stack.enter_context(safe(p).open("rb", buffering=0)) for k, p in images.items()}
        report = walk(sites, records, cams, rt.project, streams, job_sha)
    need(sp.ktotal("ALL") == 0, "uncleared pool")
    need(stage.check_stage(job_sha, for_prediction=True) == job, "input changed during audit")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("mode", choices=("headers", "receipts"))
    parser.add_argument("job_sha256")
    parser.add_argument("freeze_sha256")
    parser.add_argument("--prediction-sha256")
    args = parser.parse_args()
    need(sys.flags.isolated and sys.dont_write_bytecode and sys.flags.utf8_mode, "use -I -B -X utf8")
    if args.prediction_sha256 is not None:
        need(args.mode == "receipts" and pin(args.prediction_sha256), "unnecessary seal")
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
              "BLIS_NUM_THREADS", "OMP_THREAD_LIMIT"):
        os.environ[k] = "1"
    sys.addaudithook(readonly)
    root = Path.cwd()
    stage, job = bootstrap(root, args.job_sha256, args.freeze_sha256)
    report, images = headers(root, stage, job)
    summary = dict(schema="R069.sensor.1", mode=args.mode, job_sha256=args.job_sha256,
                   freeze_sha256=args.freeze_sha256, prediction_sha256=args.prediction_sha256, headers=report)
    if args.mode == "receipts":
        summary.update(receipts(root, stage, job, args.job_sha256, args.prediction_sha256, images))
    print(encode(summary).decode().rstrip())


if __name__ == "__main__":
    main()
