"""Rebuild the terrain estimates from the three opened images. Truth lives in score_grid."""
import argparse
import json
import time
import numpy as np

from dense import initial, refine_bundle
from flat import negative_control
from geometry import orbit, ROOT, build
from strips import artificial
from directions import search

OUT = ROOT / "local/wide_stereo/flat"
DEV = ROOT / "local/lalt_sim/dev"


def estimate(views, images, guess):
    a = initial(views, images, guess["height_m"], guess["bias_px"])
    b = refine_bundle(a)
    c = negative_control(a["images"], a["residual_init_m"], a["slopes"], b["gs"], b["gs_usable"])
    return {**a, **b, **c}


def run(directory, *, verify=False):
    directory.mkdir(parents=True, exist_ok=True)
    with orbit.pair() as cams:
        for name in ("1", "2", "3"):
            start = time.perf_counter()
            lon, lat, imgs = artificial(DEV/name/"image.npz")
            views = build(cams, lon, lat)
            meta = search(views, imgs)
            if meta["status"] != "ok":
                raise ValueError("changed development bootstrap")
            p = meta["refined"][0]
            record = estimate(views, imgs, p)
            target = directory/(name+".npz")
            if verify:
                with np.load(target, allow_pickle=False) as previous:
                    if set(previous.files) != set(record):
                        raise ValueError("different fields")
                    for k, v in record.items():
                        np.testing.assert_array_equal(v, previous[k], err_msg=k)
            else:
                np.savez(target, **record)
                (directory/(name+".json")).write_text(
                    json.dumps(meta, allow_nan=False, indent=2)+"\n", "utf-8", newline="\n")
            print(name, len(record), round(time.perf_counter()-start, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    run(OUT, verify=parser.parse_args().verify)
