"""Smoke-test real imports and top-level wrappers in a disposable source-only tree."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
MAIN_CODE = "4d9454aaf9b8e8d6bc020847a136a36dcb833184"


def stage(root):
    for name in ("sources.json", "camera_sources.json"):
        lock = json.loads((HERE/name).read_text(encoding="utf8"))
        for relative, expected in lock["sha256_lf"].items():
            if not relative.endswith(".py") or ".." in Path(relative).parts:
                raise AssertionError("not source code")
            source = subprocess.check_output(["git", "show", MAIN_CODE+":"+relative], cwd=HERE)
            if hashlib.sha256(source.replace(b"\r\n", b"\n")).hexdigest() != expected:
                raise AssertionError(relative)
            f = root/relative
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(source)
    # Only an artificial origin, a pinned code reference and the public frame.
    # Deliberately no catalogue, inputs table, label or kernel copies.
    plan = dict(products=["M1112885551RC", "M1112899753RC"], radius_m=1737400,
                reference_frame="MOON_ME_DE421", catalogue=[0., 0.], code_reference=MAIN_CODE)
    (root/"04_月球数据/next_orbit/plan.json").write_text(json.dumps(plan), encoding="utf8")
    package = root/"05_算法代码/jackson_pair"
    package.mkdir()
    for f in (*HERE.glob("*.py"), HERE/"sources.json", HERE/"camera_sources.json"):
        (package/f.name).write_bytes(f.read_bytes())
    return package/"test_import.py"


def exercise():
    import numpy as np
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    root = HERE.parents[1]
    sys.path[:0] = [str(root/"04_月球数据"), str(root/"05_算法代码")]
    path = sys.path.copy()
    import jackson_pair as jp
    from jackson_pair import diagnostics, synthetic
    from jackson_pair.test_target import artificial
    from next_orbit import runtime

    if (jp.rt is not runtime or jp.ROOT != root or jp.rt.CENTER != (0., 0.)
            or "runtime" in sys.modules or "double_right" in sys.modules):
        raise AssertionError("wrong module isolation")
    # Never enter runtime.pair. Hand the top-level wrappers an analytical pair.
    cams = artificial()
    native = synthetic.strips(cams)
    result, maps = jp.solve_pair(cams, 0., 0., native)
    if result["status"] != "ok" or abs(result["chosen"]["height_m"]-48.) > .5:
        raise AssertionError("failed top-level solve")
    views = jp.build_views(cams, 0., 0., native)
    if any(v["same_domain"] != 27 for v in diagnostics.check_projection(views)):
        raise AssertionError("position mismatch")
    for methods, old in ((jp.METHODS, False), (jp.SIX, True)):
        errors = diagnostics.motion_errors(views, maps, six_only=old)
        if tuple(errors) != methods[1:]:
            raise AssertionError("diagnostic keys")
    for key in jp.METHODS[1:]:
        direct = jp.orientation(maps[key], maps["plane"], maps["slopes"])
        np.testing.assert_equal(direct, maps[key+"_inside"])
    other = jp.independent_route(cams, 0., 0., native, result)
    if "sparse" in result or other["sparse"]["status"] != "empty_bounds" or path != sys.path:
        raise AssertionError("side effect or implicit station lookup")
    print("28 sources, top-level solve, 6/10 masks, empty bounds, import isolation OK",
          result["chosen"], int(maps["common6"].sum()), int(maps["common"].sum()))


if __name__ == "__main__":
    if sys.argv[1:] == ["--staged"]:
        exercise()
    elif len(sys.argv) == 1:
        with tempfile.TemporaryDirectory(prefix="check_", dir=HERE) as folder:
            script = stage(Path(folder))
            subprocess.run([sys.executable, "-B", str(script), "--staged"], cwd=folder, check=True)
    else:
        raise SystemExit("run without arguments")
