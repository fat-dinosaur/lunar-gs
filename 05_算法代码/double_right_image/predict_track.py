"""E008 isolated CPU prediction or source-only idempotent seal from signed outputs."""
from argparse import ArgumentParser
import os
from pathlib import Path
import sys
from time import perf_counter

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "OMP_THREAD_LIMIT"):
    os.environ[variable] = "1"
os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"

import contract as c
from prediction_stage import check_stage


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


def run(job_sha256, worker, workers):
    selection = assigned(worker, workers)
    check_stage(job_sha256, for_prediction=False)
    out = c.ROOT/"out"
    check_out(out, complete=False)
    c.require(not (out/"sealed").exists(), "prediction already sealed or sealing in progress")
    from delivery import read_case, save_case
    from observables import positions
    import sensor

    package = c.ROOT/"local/pkg/Lib/site-packages"
    sys.path[:0] = [str(package), str(c.HERE.parent)]
    import double_right as model
    import spiceypy
    c.require(model.ROOT == c.ROOT and tuple(model.METHODS) == c.METHODS and
              model.PIDS == c.PIDS and Path(spiceypy.__file__).resolve() ==
              package/"spiceypy/__init__.py" and spiceypy.__version__ == "8.4.0", "wrong bindings")
    sites = positions()
    pair = sensor.images(model.rt, job_sha256)
    with model.rt.pair(shared=c.ROOT, solution="grail", timing="pds3", bus="v02") as cams:
        for i in selection:
            start = perf_counter()
            site = sites[i]
            directory = out/site["key"]
            b = c.binding(site, job_sha256)
            strips = sensor.native(cams, model, site, pair)
            info = sensor.describe(cams, model, site, strips)
            saved = (directory/"receipt.json").is_file()
            if not saved:
                args = (cams, site["lon_E"], site["lat_N"], strips)
                result, maps = model.solve_pair(*args)
                result = model.independent_route(*args, result)
                save_case(directory, b, info, result, maps)
            r, _ = read_case(directory, b)
            c.require(c.encode(info) == c.encode(r["sensor"]), "strip identity mismatch")
            print(site["key"], "verified" if saved else "saved",
                  round(perf_counter()-start, 3), flush=True)
    c.require(cams.model.sp.ktotal("ALL") == 0, "camera context was not closed")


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
    """A receipt is public only after the complete 219-station ledger is present."""
    from delivery import persist, read_case
    c.require(c.sha(c.encode(job)) == job_sha256, "wrong seal identity")
    c.require(tuple(p["key"] for p in stations) == c.KEYS, "incomplete station list")
    check_out(out, complete=True)
    sealed = out/"sealed"
    sealed.mkdir(exist_ok=True)
    records = []
    for site in stations:
        key = site["key"]
        r, raw = read_case(out/key, c.binding(site, job_sha256))
        validate_sensor(r["sensor"])
        persist(sealed/(key+".json"), raw)
        records.append(dict(key=key, site=site["site"], receipt_sha256=c.sha(raw),
                            status=r["result"]["status"]))
    manifest = dict(schema=c.SCHEMA, job=job, job_sha256=job_sha256, records=records)
    payload = c.encode(manifest)
    persist(sealed/"prediction.json", payload)
    signature = c.sha(payload)
    c.read_seal(sealed, signature)
    return signature


def seal(job_sha256):
    job = check_stage(job_sha256, for_prediction=False)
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
