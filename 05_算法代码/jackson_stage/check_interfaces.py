"""Offline interface check with an artificial job built from a fixed public snapshot.

No actual asset directories, generated cases, prediction commands, camera contexts,
score commands or jobs in the project cache. Run as a standalone script with -B.
"""
import ast
import copy
import csv
import io
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import prediction_stage as p

REV = "7d06457b2e7dcfd88b29ab57be29ab3dde707809"
ALG = "05_算法代码/"


def public(name):
    p.require(not name.startswith("local/") and name.startswith((p.DATA, ALG)), "public code only")
    if name.startswith(p.CODE):
        return (p.HERE/Path(name).name).read_bytes()
    return subprocess.check_output(["git", "--no-lazy-fetch", "--no-replace-objects", "show",
                                    REV+":"+name], cwd=p.ROOT)


def put(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes(data)
    return p.sha(data)


def definitions(path, names, env):
    tree = ast.parse(public(path))
    tree.body = [x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name in names
                 or isinstance(x, ast.Assign) and getattr(x.targets[0], "id", None) in names]
    p.require(len(tree.body) == len(names), "upstream fields changed")
    exec(compile(tree, path, "exec"), env)
    return SimpleNamespace(**{k: env[k] for k in names})


def synthetic_report(base):
    """Exercise only layout checks and summary logic on marker files and five invented verdicts."""
    blind = ALG+"jackson_blind/"
    sim = p.DATA+"next_sim/"
    seal = definitions(blind+"seals.py", ["inventory", "role_paths", "regular", "IDS", "SCHEMA", "require"],
                       dict(Path=Path))
    release = definitions(sim+"release14.py", ["COUNT", "public_layout"], dict(plain=seal.regular, need=p.require))
    gate = definitions(blind+"gate.py", ["decision"], dict(IDS=seal.IDS, require=p.require))
    data, vault, separate = (base/name for name in ("images", "vault", "labels"))
    for k in seal.IDS["test"]:
        for name in ("image.npz", "truth.npz", "checks.json"):
            put(vault/k/name, b"not an array")
        put(data/k/"image.npz", b"not an array")
        put(separate/k/"truth.npz", b"not an array")
    release.public_layout(data, True)
    p.require(len(seal.role_paths(data, "test", "image.npz")) == release.COUNT == 5
              and len(seal.role_paths(separate, "test", "truth.npz")) == 5, "case layout")
    try:
        seal.role_paths(vault, "test", "truth.npz")
    except ValueError:
        pass
    else:
        raise AssertionError("the mixed private vault must not be accepted")
    prediction = definitions(blind+"predict.py", ["FIELDS"], {})
    score = definitions(blind+"score.py", ["FIELDS"], {})
    body = ast.parse(public(sim+"release14.py"))
    payload, = [n.value for n in ast.walk(body) if isinstance(n, ast.Assign)
                and getattr(n.targets[0], "id", None) == "payload" and isinstance(n.value, ast.Call)
                and getattr(n.value.func, "id", None) == "dict"]
    body = ast.parse(public(sim+"simulate.py"))
    truth, = [stmt.value for n in ast.walk(body) if isinstance(n, ast.FunctionDef) and n.name == "truth"
              for stmt in n.body if isinstance(stmt, ast.Return)]
    p.require({k.arg for k in payload.keywords} == prediction.FIELDS
              and {k.arg for k in truth.keywords} == score.FIELDS, "array keys changed")
    body = ast.parse(public(blind+"score.py"))
    tables, = [n.value for n in ast.walk(body) if isinstance(n, ast.Assign)
               and getattr(n.targets[0], "id", None) == "tables"]
    keys = ast.literal_eval(tables.generators[0].iter)
    rows = [dict(key=k, qualified=int(k) <= 4, qualified10=int(k) <= 3, dangerous=False)
            for k in seal.IDS["test"]]
    summary = gate.decision("test", rows)
    summary.update(schema=seal.SCHEMA, prediction_sha256="1"*64, artifacts={k: p.sha(k.encode()) for k in keys})
    p.passage(dict(summary=p.SUMMARY, summary_sha256=p.sha(p.encode(summary)),
                   prediction_sha256=summary["prediction_sha256"]), summary)
    print("artificial release layouts and common6 decision verified; mixed vault rejected")
    return summary


def prepare(root):
    for name in p.inventory():
        if name == p.PROTOCOL:
            continue
        data = public(name)
        if name.endswith(".py"):
            ast.parse(data)
        put(root/name, data)
    seen = p.preview(root)
    p.require(seen["missing"] == [p.PROTOCOL] and seen["prediction"] is None, "unexpected snapshot")
    original = p.inputs(root)
    print("public sources", len(seen["present_sha256"]), "of", len(p.inventory()),
          "real roster commitment from metadata only", p.sha(p.encode(original)))
    put(root/p.PROTOCOL, b'{"id":"synthetic-only"}\n')
    src = p.source_list(root)
    for spec in ("sources.json", "camera_sources.json"):
        manifest = p.parse((root/ALG/"jackson_pair"/spec).read_bytes())["sha256_lf"]
        p.require(all(src[k] == v for k, v in manifest.items()), "incomplete binding")
        print(spec, len(manifest))
    # Verify the actual historical queries in the issuing checkout. All ten files are public.
    p.snapshot_module().verify_checkout(p.ROOT, p.PINS)
    p.require(p.snapshot_module().queries(root, p.PINS) == p.snapshot_module().queries(p.ROOT, p.PINS),
              "different snapshot bytes")


def pseudo_job(root, summary):
    """Replace only the input commitments in scratch copies, never in the production tree."""
    fixture = copy.deepcopy(p.PINS)
    assets = fixture["inputs"]
    dirs = [root.parent/f"mock_{i}" for i in range(3)]
    for name in assets:
        index, = [i for i, prefix in enumerate(p.GROUPS) if name.startswith(prefix)]
        leaf = name[len(p.GROUPS[index]):]
        assets[name] = put(dirs[index]/leaf, b"fixture-"+leaf.encode())
    catalog = p.DATA+"next_images/products.json"
    records = p.parse((root/catalog).read_bytes())
    for row in records:
        pid = row["id"]
        row.update(image_sha256=assets[p.GROUPS[0]+pid+".IMG"], label_sha256=assets[p.GROUPS[1]+pid+".xml"],
                   header_sha256=assets[p.GROUPS[1]+pid+".lbl"])
    fixture["fixed"][catalog] = put(root/catalog, p.encode(records))
    table = p.DATA+"next_orbit/inputs.csv"
    with (root/table).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        name = p.GROUPS[1]+row["file"]
        if name in assets:
            row["sha256"], row["bytes"] = assets[name], str(len(b"fixture-"+row["file"].encode()))
        writer.writerow(row)
    fixture["fixed"][table] = put(root/table, text.getvalue().encode())
    new = put(root/p.CODE/"whitelist.json", p.encode(fixture))
    script = root/p.CODE/"prediction_stage.py"
    put(script, script.read_bytes().replace(p.PINS_SHA.encode(), new.encode()))
    gate = dict(summary=p.SUMMARY, summary_sha256=put(root/p.SUMMARY, p.encode(summary)),
                prediction_sha256=summary["prediction_sha256"])
    history = p.snapshot_module()
    issuer = p.ROOT

    def checkout(folder, pins):
        # The temporary source overlay is not a second checkout. Prove identity with the real signed blobs.
        p.require(folder == root and history.queries(folder, pins) == history.queries(issuer, pins), "object mismatch")

    with (patch.object(p, "PINS", fixture), patch.object(p, "PINS_SHA", new), patch.object(p, "ROOT", root),
          patch.object(Path, "cwd", return_value=root), patch.object(history, "verify_checkout", checkout)):
        lock = dict(id="E014", prediction=p.source_list(root), gate=gate, assets_sha256=p.sha(p.encode(p.inputs(root))))
        h = put(root/p.LOCK, p.encode(lock))
        return p.stage(h, images=dirs[0], orbit=dirs[1], spice=dirs[2])


def exercise(job, h):
    def restrict(event, args):
        if event == "subprocess.Popen":
            if "git" in str(args[1]).lower():
                raise AssertionError("job attempted to invoke git")
            raise FileNotFoundError("offline import check")
        if event.startswith("socket.") and event != "socket.gethostname":
            raise RuntimeError("no network")
        if event == "open" and isinstance(args[0], (str, bytes)):
            path = Path(os.fsdecode(args[0])).absolute()
            if path.is_relative_to(p.ROOT/"local") or (path.is_relative_to(p.ROOT) and not path.is_relative_to(job)):
                raise RuntimeError("not an isolated input")

    # Torch formats its importer stack on Windows. Cache this test file before isolation.
    import linecache
    linecache.getlines(__file__)
    sys.addaudithook(restrict)
    sys.path[:0] = [str(job/key) for key in (p.CODE, ALG+"jackson_image", ALG, p.DATA)]
    for name in ("prediction_stage", "history"):
        del sys.modules[name]
    import prediction_stage as stage
    stage.check_stage(h)
    import contract
    import delivery
    import sensor
    import jackson_pair
    import numpy as np
    from next_orbit.support import read_windows
    p.require(stage.ROOT == sensor.ROOT == contract.ROOT == jackson_pair.ROOT == job
              and stage.PIDS == sensor.PIDS == contract.PIDS == jackson_pair.PIDS
              and stage.SCHEMA == contract.SCHEMA and set(contract.KEYS) == stage.KEYS
              and len(contract.METHODS) == 10 and len(contract.MASKS) == 3, "contract mismatch")
    record = stage.check_stage(h, for_prediction=True)
    p.require(stage.encode(record) == contract.encode(record), "record encoding")
    # Import the real source modules only. Never enter pair(), load assets or call a solver.
    rt = jackson_pair.rt
    from next_orbit import gate, reference, inputs, direct
    p.require(rt.PIDS == p.PIDS and len(gate.locked()[0]) == 436, "isolated gate or runtime")
    try:
        reference.git("rev-parse", "HEAD")
    except ValueError:
        pass
    else:
        raise AssertionError("unexpected query accepted")
    windows = read_windows()
    with (job/p.DATA/"next_region/centers.csv").open(encoding="utf-8-sig", newline="") as f:
        for win, row in zip(windows.values(), csv.DictReader(f), strict=True):
            p.require(win.site == row["window"] and win.orbit == int(row["orbit"])
                      and abs(float(row["lon_e"])-win.lon_e_deg) < 1.e-9
                      and abs(float(row["lat_n"])-win.lat_n_deg) < 1.e-9
                      and win.stable_64 and win.interpolated == "checked", "window contract")
    print("offline staged bindings and public windows verified", len(windows))
    cams = {pid: SimpleNamespace(span=sensor.SCIENCE) for pid in p.PIDS}

    def project(*args):
        return {pid: dict(sample=1000., line=line, inside=True) for pid, line in zip(p.PIDS, [500.5, 702.5])}

    model = SimpleNamespace(rt=SimpleNamespace(PIDS=p.PIDS, project=project), Strip=jackson_pair.Strip)
    site = dict(lon_E=1., lat_N=2.)
    imgs = [np.broadcast_to(np.arange(5064, dtype="<i2")+i, (52224, 5064)) for i in (1, 2)]
    strips = sensor.native(cams, model, site, imgs)
    info = sensor.describe(cams, model, site, strips)
    p.require(info["finite"] == [2000000]*2 and info["actual_line0"] == [300, 502]
              and info["strip_sha256"] == [delivery.identify(x.data) for x in strips], "artificial receipt")
    print("two simulated strips verified", info["actual_line0"])


if __name__ == "__main__":
    p.require(sys.dont_write_bytecode, "run with -B")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    with TemporaryDirectory(dir=p.HERE, prefix="only_public_") as folder:
        base = Path(folder)
        root = base/"scratch"
        report = synthetic_report(base)
        prepare(root)
        job_sha = pseudo_job(root, report)
        previous = Path.cwd()
        try:
            os.chdir(root/p.JOB)
            exercise(root/p.JOB, job_sha)
        finally:
            os.chdir(previous)
