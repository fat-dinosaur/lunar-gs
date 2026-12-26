"""Offline integration on public code, the horizontal ledger and synthetic stand-ins.

Run standalone with -B. No real stage directory, image, label, kernel, prediction
or score is used. Test files live below this script and are ephemeral.
"""
import ast
from contextlib import chdir
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import prediction_stage as p
from test_stage import put, sandbox

PUBLIC = p.ROOT
ALG = "05_算法代码/"


def verify_public():
    info = p.preview(PUBLIC)
    p.require(info["prediction"] and not info["missing"], "incomplete public integration")
    history = p.snapshot_module()
    history.verify_checkout(PUBLIC, p.PINS)
    table = history.queries(PUBLIC, p.PINS)
    p.require(len(table) == 11, "unexpected snapshot")
    print("public files", len(info["prediction"]), "history", len(p.PINS["objects"]),
          "allowed requests", len(table), "assets", len(info["assets"]), info["assets_sha256"])
    return info["prediction"], table


def populate(f, registered, table):
    # Only replace executable/public files in the temporary test fixture. Keep
    # the synthetic input inventory, artificial report and fake local files.
    special = {p.DATA+"eimmart_orbit/inputs.csv", p.DATA+"eimmart_images/products.json",
               p.CODE+"whitelist.json"}
    for name, expected in registered.items():
        if name in special:
            continue
        raw = (PUBLIC/name).read_bytes()
        p.require(p.sha(raw) == expected, "changed after inventory")
        if name.endswith(".py"):
            ast.parse(raw)
        if name in p.PINS["fixed"]:
            p.PINS["fixed"][name] = expected
        put(f.root/name, raw)
    pins_sha = put(f.root/p.CODE/"whitelist.json", p.encode(p.PINS))
    script = f.root/p.CODE/"prediction_stage.py"
    raw = script.read_bytes()
    old_sha = p.sha((PUBLIC/p.CODE/"whitelist.json").read_bytes()).encode()
    p.require(raw.count(old_sha) == 1, "cannot install fixture whitelist")
    put(script, raw.replace(old_sha, pins_sha.encode()))
    history = p.snapshot_module()

    def match_snapshot(root, pins):
        p.require(root == f.root and history.queries(root, pins) == table, "unverified history copy")

    # This synthetic source folder has no Git. Its snapshot is compared byte for
    # byte to the checkout verified above, including every served Git response.
    with (patch.object(p, "PINS_SHA", pins_sha), patch.object(history, "verify_checkout", match_snapshot)):
        f.lock["prediction"] = p.source_list(f.root)
        freeze = put(f.root/p.LOCK, p.encode(f.lock))
        return p.stage(freeze, **f.sources)


def exercise(job, h):
    active = True

    def restrict(event, args):
        if not active:
            return
        if event == "subprocess.Popen":
            if "git" in str(args[1]).lower():
                raise AssertionError("job invoked Git")
            raise FileNotFoundError("no subprocess in integration check")
        if event == "import" and args[0] == "spiceypy":
            raise AssertionError("no physical camera")
        if event == "open" and isinstance(args[0], (str, bytes)):
            path = Path(os.fsdecode(args[0])).absolute()
            if path.is_relative_to(PUBLIC) and not path.is_relative_to(job):
                raise AssertionError("read outside temporary job")

    sys.addaudithook(restrict)
    try:
        sys.path[:0] = [str(job/key) for key in (p.CODE, ALG+"eimmart_image", ALG, p.DATA)]
        for name in ("prediction_stage", "history"):
            del sys.modules[name]
        import predict_track as runner
        record = runner.check_stage(h)
        import prediction_stage as stage
        import contract
        import observables
        import sensor
        import delivery
        import eimmart_pair as model
        import numpy as np
        from eimmart_orbit import support
        p.require(stage.ROOT == sensor.ROOT == contract.ROOT == model.ROOT == job
                  and stage.PIDS == sensor.PIDS == contract.PIDS == model.PIDS
                  and stage.ARTIFICIAL == contract.ARTIFICIAL and stage.SCHEMA == contract.SCHEMA
                  and set(contract.KEYS) == stage.KEYS and model.METHODS == contract.METHODS,
                  "incompatible contracts")
        p.require(record == stage.check_stage(h, for_prediction=True)
                  and stage.encode(record) == contract.encode(record), "fixture record")
        protocol = stage.parse((job/stage.PROTOCOL).read_bytes())
        p.require(protocol["id"] == "E020" and protocol["methods"] == list(model.METHODS)
                  and [protocol[k] for k in ("sites", "required_orbits", "frames", "beams", "same", "cross")]
                  == [contract.COUNT, contract.TRACKS, contract.FRAMES, contract.BEAMS,
                      contract.SAME, contract.CROSS], "protocol mismatch")
        # Resolve the actual public solver/runtime bindings, but never enter
        # rt.pair() or solve_pair(). load() only checks marker bytes here.
        rt = model.rt
        from next_orbit import reference
        from eimmart_orbit import contract as geometry
        p.require(rt.PIDS == stage.PIDS and geometry.git is reference.git, "wrong query transport")
        sites = observables.positions()
        centers, cameras = rt.locked()
        windows = support.read_windows()
        p.require(list(windows) == [v["site"] for v in sites] == [c["site"] for c in centers]
                  and [row["pid"] for row in cameras] == list(stage.PIDS), "camera or window order")
        for site, window in zip(sites, windows.values(), strict=True):
            runner.approved_bounds(site, window)
        names = [path.name for path in rt.load("grail", "v02", "v07")]
        p.require(len(names) == 12 and set(stage.PRIMARY.values()) <= set(names)
                  and names[-1] == "e020_v02.bc", "invalid marker kernel roster")
        for request in (("rev-parse", "HEAD"), ("show", geometry.PIN+":"+stage.DATA+"eimmart_region/PLAN.md"),
                        ("show", geometry.PIN+":"+stage.DATA+"next_orbit/inputs.csv")):
            try:
                reference.git(*request)
            except ValueError:
                continue
            raise AssertionError("unregistered history query accepted")
        p.require("spiceypy" not in sys.modules and "torch" not in sys.modules, "unexpected runtime")
        print("isolated windows", len(windows), "kernel markers", len(names), "denied queries", 3)

        def project(*args):
            return {pid: dict(inside=True, sample=1000., line=line)
                    for pid, line in zip(stage.PIDS, (500.5, 702.5))}

        fake = SimpleNamespace(rt=SimpleNamespace(PIDS=stage.PIDS, project=project), Strip=model.Strip)
        cams = {pid: SimpleNamespace(span=sensor.SCIENCE) for pid in stage.PIDS}
        imgs = [np.broadcast_to(np.arange(5064, dtype="<i2")+i, (52224, 5064)) for i in (1, 2)]
        site = dict(lon_E=1., lat_N=2.)
        strips = sensor.native(cams, fake, site, imgs)
        info = sensor.describe(cams, fake, site, strips)
        runner.validate_sensor(info)
        p.require(info["finite"] == [2000000]*2 and info["actual_line0"] == [300, 502]
                  and info["strip_sha256"] == [delivery.identify(x.data) for x in strips], "sensor mismatch")
        print("artificial strip origins", info["actual_line0"])
    finally:
        active = False


if __name__ == "__main__":
    p.require(sys.dont_write_bytecode, "run with -B")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                "BLIS_NUM_THREADS", "OMP_THREAD_LIMIT"):
        os.environ[key] = "1"
    sys.addaudithook(p.offline)
    sources, responses = verify_public()
    with sandbox() as fixture:
        signature = populate(fixture, sources, responses)
        with chdir(fixture.job):
            exercise(fixture.job, signature)
