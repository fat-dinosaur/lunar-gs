"""Phase B only. Verify image and map identities. No model fitting or scoring imports."""
import json
import sys
from types import ModuleType
from pathlib import Path
import numpy as np

from blind import CORE, HERE, PROT, TERRAIN, W, blob, check, coordinates, sha


def fingerprint(a):
    header = json.dumps([list(a.shape), a.dtype.str], indent=2)+"\n"
    return sha(header.encode("ascii")+a.tobytes(order="C"))


def generator():
    # Pinned and reviewed terrain-only blob. Do not import the project package or its estimators.
    module = ModuleType("r007_terrain_spec")
    sys.modules[module.__name__] = module
    try:
        exec(compile(blob(TERRAIN), TERRAIN, "exec"), module.__dict__)
    finally:
        del sys.modules[module.__name__]
    return module


def regenerate(cache):
    cfg = json.loads(blob(PROT+".json"))
    spec = generator()
    count, checked, high, reused, clean_check = 0, 0, 0., 0, 0
    seeds = [int(s[8:]) for s in cfg["roles"]["evaluation"]]
    for setting in cfg["conditions"]:
        c = setting["key"]
        sensor = spec.Sensor(**cfg["sensor"], noise_sd=setting["noise_sd"])
        for s in seeds[:setting["seed_count"]]:
            for d in setting["diameters"]:
                ref, masks = coordinates(s, d)
                class Translated(spec.Terrain):
                    def _rays(self, world, u, y, angle):
                        dx = setting["shift_px"]*cfg["gsd_m"] if angle == setting["angles"][1] else 0.
                        return super()._rays(world, u-dx, y, angle)

                scene = Translated(s, d)
                for agreed, frozen in zip(masks, scene.regions()):
                    np.testing.assert_array_equal(agreed, frozen[CORE])
                    check(agreed.sum() == frozen.sum(), "mask crossed boundary")
                saved = None
                for world, truth in zip(W, ref):
                    delta = abs(scene.ground(world)[CORE]-truth)
                    high = max(high, delta.max())
                    check(delta.max() < 1.e-12, "independent ground")
                    clean, noisy = scene.observe(world, setting["angles"], sensor=sensor, noise_seed=s*256+d,
                                                 sun_offsets_deg=[(0, 0), setting["delta_light_deg"]])
                    check(noisy.min() > 0 and noisy.max() < 1, "sensor clipping")
                    if saved is None:
                        saved = noisy-clean
                    else:
                        np.testing.assert_allclose(saved, noisy-clean, atol=2.e-16, rtol=0)
                        reused += 1
                    tag = f"{c}_{s}_{d}_{world}"
                    with np.load(cache/(tag+".npz"), allow_pickle=False) as f:
                        check(fingerprint(noisy.astype("<f4")) == str(f["image"]), tag+" image")
                        count += 1
                        for method in cfg["methods"]:
                            check(fingerprint(f[method]) == str(f["digest_"+method]), tag+" "+method)
                            checked += 1
                if c == "main":
                    # Matched nadir under design light is a property of the simulator.
                    y, x = np.mgrid[:64, :64]*.5-15.75
                    sun = spec._sun((0, 0))
                    def design(kind):
                        _, gx, gy = scene.surface(kind, x, y)
                        return scene._optics(kind, x, y, gx, gy, sun)[1]
                    np.testing.assert_array_equal(design("P"), design("M"))
                    clean_check += 1
    return dict(n_images=count, n_heights=checked, max_ground_delta_m=high,
                checked_noise_pairs=reused, checked_nadir=clean_check, terrain_sha256=sha(blob(TERRAIN)))


if __name__ == "__main__":
    import argparse
    from blind import dump
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = dump(regenerate(args.cache), pretty=True)
    if args.check:
        check(result == (HERE/"images.json").read_text("utf8").strip(), "image verification")
        print("R007 image provenance verified")
    else:
        print(result)
