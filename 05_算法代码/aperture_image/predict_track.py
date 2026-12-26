"""E022 isolated CPU prediction or source-only idempotent seal from signed outputs."""
from argparse import ArgumentParser
import os
from pathlib import Path
import sys
from time import perf_counter

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "OMP_THREAD_LIMIT"):
    os.environ[variable] = "1"
os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import contract as c

c.require(c.HERE == Path(__file__).resolve().parent, "wrong image contract")
STAGE = c.HERE.parent/"aperture_stage"


def check_stage(job_sha256):
    """Import the stage checker only for real commands. No assets for source-only sealing."""
    sys.path.insert(0, str(STAGE))
    import prediction_stage
    c.require(Path(prediction_stage.__file__).resolve() == STAGE/"prediction_stage.py",
              "wrong stage module")
    return prediction_stage.check_stage(job_sha256, for_prediction=False)


def offline(event, args):
    if event in ("socket.connect", "socket.getaddrinfo", "urllib.Request"):
        raise RuntimeError("network access is disabled")


def assigned(worker, workers):
    c.require(0 <= worker < workers <= c.COUNT, "invalid worker assignment")
    return range(worker, c.COUNT, workers)


def check_out(out, *, complete):
    if not out.exists() and not complete:
        return
    names = {x.name for x in out.iterdir()}
    c.require(names <= set(c.KEYS) | {"sealed"} and
              (not complete or set(c.KEYS) <= names), "incorrect station denominator")
    for name in names:
        path = c.clean(out/name)
        c.require(path.is_dir(), "unexpected station path")
        permitted = {k+".json" for k in c.KEYS} | {"prediction.json"} if name == "sealed" else c.MAP_FILES
        for x in path.iterdir():
            c.require(x.name.removesuffix(".part") in permitted, "extra output")
            # A different worker may be renaming its .part file concurrently.
            try:
                c.require(not x.is_symlink() and not x.is_junction() and x.stat().st_nlink == 1,
                          "linked output")
            except FileNotFoundError:
                if complete or not x.name.endswith(".part"):
                    raise


def approved_bounds(site, window):
    c.require(site["site"] == window.site and site["orbit"] == window.orbit and
              abs(site["lon_E"]-window.lon_e_deg) < 1.e-9 and
              abs(site["lat_N"]-window.lat_n_deg) < 1.e-9, "wrong camera window")
    c.require(window.stable_64 and window.interpolated == "checked", "unverified camera window")
    return [list(pair) for pair in window.windows_64_m]


def predict_one(out, site, bounds, job_sha256, cams, model, sensor, pair):
    """Compute once or verify an interrupted job's completed window without a new fit."""
    from delivery import read_case, save_case
    directory = out/site["key"]
    b = c.binding(site, job_sha256)
    strips = sensor.native(cams, model, site, pair)
    info = sensor.describe(cams, model, site, strips)
    validate_sensor(info)
    saved = (directory/"receipt.json").is_file()
    if not saved:
        args = (cams, site["lon_E"], site["lat_N"], strips)
        result, maps = model.solve_pair(*args)
        result = model.independent_route(*args, result, bounds=bounds)
        save_case(directory, b, info, result, maps)
    r, _ = read_case(directory, b)
    c.require(c.encode(info) == c.encode(r["sensor"]), "strip identity mismatch")
    return "verified" if saved else "saved"


def run(job_sha256, worker, workers):
    selection = assigned(worker, workers)
    check_stage(job_sha256)
    out = c.ROOT/"out"
    check_out(out, complete=False)
    c.require(not (out/"sealed").exists(), "prediction already sealed or sealing in progress")
    from observables import positions
    import sensor

    package = c.ROOT/"local/pkg/Lib/site-packages"
    data = c.ROOT/"04_月球数据"
    sys.path[:0] = [str(package), str(c.HERE.parent), str(data)]
    import aperture_pair as model
    from eimmart_orbit import support
    import spiceypy
    c.require(Path(sensor.__file__).resolve() == STAGE/"sensor.py" and
              Path(model.__file__).resolve() == c.HERE.parent/"aperture_pair/__init__.py" and
              Path(support.__file__).resolve() == data/"eimmart_orbit/support.py" and
              tuple(model.METHODS) == c.METHODS and model.PIDS == c.PIDS and
              Path(spiceypy.__file__).resolve() == package/"spiceypy/__init__.py" and
              spiceypy.__version__ == "8.4.0", "wrong bindings")
    sites = positions()
    windows = support.read_windows()
    c.require(list(windows) == [x["site"] for x in sites], "camera window order")
    limits = [approved_bounds(site, windows[site["site"]]) for site in sites]
    pair = sensor.images(model.rt, job_sha256)
    with sensor.main_pair(model.rt, spiceypy) as cams:
        for i in selection:
            start = perf_counter()
            state = predict_one(out, sites[i], limits[i], job_sha256, cams, model, sensor, pair)
            print(sites[i]["key"], state, round(perf_counter()-start, 3), flush=True)


def validate_sensor(info):
    c.require(info["line0"] == info["actual_line0"] and len(info["strip_sha256"]) ==
              len(info["finite"]) == len(info["line0"]) == 2 and
              set(info["zero_height"]) == set(c.PIDS), "unregistered crop")
    for pid, line0, h, n in zip(c.PIDS, info["line0"], info["strip_sha256"], info["finite"]):
        p = info["zero_height"][pid]
        c.require(p["inside"] and 23.5 <= p["sample"] < 5023.5 and
                  round(p["line"])-200 == line0 and 0 <= line0 <= 51824 and
                  0 <= n <= 400*5000, "invalid native strip")
        c.pin(h)


def issue(out, job, job_sha256, stations):
    """A receipt is public only after the complete 364-window ledger is present."""
    from delivery import persist, read_case
    c.require(c.sha(c.encode(job)) == job_sha256, "wrong seal identity")
    c.verify_job(job)
    c.require(tuple(p["key"] for p in stations) == c.KEYS, "incomplete station list")
    check_out(out, complete=True)
    # Complete the audit before creating a seal directory. A premature seal request
    # while a worker is interrupted must not lock a partially completed job.
    payloads, records = {}, []
    for site in stations:
        key = site["key"]
        r, raw = read_case(out/key, c.binding(site, job_sha256))
        validate_sensor(r["sensor"])
        payloads[key] = raw
        records.append(dict(key=key, site=site["site"], receipt_sha256=c.sha(raw),
                            status=r["result"]["status"]))
    manifest = dict(schema=c.SCHEMA, job=job, job_sha256=job_sha256, records=records)
    payload = c.encode(manifest)
    sealed = out/"sealed"
    sealed.mkdir(exist_ok=True)
    for key, raw in payloads.items():
        persist(sealed/(key+".json"), raw)
    persist(sealed/"prediction.json", payload)
    signature = c.sha(payload)
    c.read_seal(sealed, signature)
    return signature


def seal(job_sha256):
    job = check_stage(job_sha256)
    from observables import positions
    return issue(c.ROOT/"out", job, job_sha256, positions())


if __name__ == "__main__":
    sys.addaudithook(offline)
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("job_sha256")
    commands = parser.add_subparsers(dest="action", required=True)
    p = commands.add_parser("predict")
    p.add_argument("worker", nargs="?", type=int, default=0)
    p.add_argument("workers", nargs="?", type=int, default=1)
    commands.add_parser("seal")
    args = parser.parse_args()
    if args.action == "predict":
        run(args.job_sha256, args.worker, args.workers)
    else:
        print(seal(args.job_sha256))
