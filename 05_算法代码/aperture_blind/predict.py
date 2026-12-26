"""单臂预测。只收图带，不接收标签、另臂、生成端目录或随机材料。"""
from argparse import ArgumentParser
from importlib import import_module
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aperture_blind import seals as s
from eimmart_blind import predict as original

s.require(Path(original.__file__).resolve() == s.base.HERE/"predict.py" and original.s is s.base,
          "wrong E020 prediction module")


def bind_model(arm):
    name = s.ARMS[arm]
    model = import_module(name)
    from eimmart_orbit import runtime
    import spiceypy as spice
    s.require(Path(model.__file__).resolve() == s.ALG/name/"__init__.py"
              and Path(runtime.__file__).resolve() == s.DATA/"eimmart_orbit/runtime.py"
              and spice.__version__ == "8.4.0" and spice.ktotal("ALL") == 0,
              "wrong engine, runtime, version or occupied kernel pool")
    s.require(model.N == s.base.N and model.SPACING == s.base.GSD and
              tuple(model.METHODS) == s.base.METHODS and tuple(model.PIDS) == s.base.PIDS
              and tuple(runtime.PIDS) == s.base.PIDS and runtime.R == 1737400.
              and runtime.FRAME == "MOON_ME_DE421" and model.rt is runtime,
              "wrong model, camera or frame")
    return model


def preflight(images, split):
    paths = s.role_paths(images, split, "image.npz")
    eligible = s.base.windows()
    used, checked = set(), {}
    for group, batch in paths.items():
        seen = set()
        for key, path in batch.items():
            meta, image, layout = original.read_image(path, split, key, seen)
            del image
            meta["group"] = group
            s.cohort_check(split, group, meta, layout, used)
            bounds = original.sparse_bounds(eligible, layout, meta)
            checked[group, key] = path, meta, layout, bounds
    s.require(tuple(checked) == s.order(split), "wrong input order")
    return checked


def predict(split, arm, images, out):
    root, images = s.regular(out), s.regular(images)
    s.separate(images, root.parent)
    s.require(root.name == arm and not root.exists(), "wrong or occupied arm directory")
    s.require(Path.cwd().resolve() == s.PROJECT, "run from the merged repository root")
    code = s.sources()
    checked = preflight(images, split)
    old = sys.path[:]
    sys.path[:0] = [str(s.DATA), str(s.ALG)]
    try:
        model = bind_model(arm)
        root.mkdir(parents=True)
        groups = {}
        with model.rt.pair() as cams:
            backend = original.camera_state(cams)
            for group in s.GROUPS[split]:
                folder = root/group
                folder.mkdir()
                cases = []
                for key in s.keys(split):
                    path, meta, layout, bounds = checked[group, key]
                    current, image, _ = original.read_image(path, split, key, set())
                    s.require(current["image_sha256"] == meta["image_sha256"],
                              "image changed after preflight")
                    result, maps = original.run_case(model, cams, meta, image, bounds)
                    cases.append(s.base.store_case(folder, meta, result, maps, layout))
                    del image, result, maps
                h = s.group_header(split, arm, group, code, cases)
                groups[group] = s.write_new(folder/"prediction.json", s.encode(h))
        s.require(not cams and not cams.model.SCENES and backend.ktotal("ALL") == 0,
                  "CSPICE state not cleared")
    finally:
        sys.path[:] = old
    s.require(s.sources() == code, "source changed during prediction")
    return s.write_new(root/"prediction.json", s.encode(s.arm_header(split, arm, code, groups)))


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("split", choices=s.GROUPS)
    ap.add_argument("--arm", choices=s.ARMS, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    print(predict(**vars(ap.parse_args())))
