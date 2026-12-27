"""Local single-process projection benchmark. Timings are observations, not checksums."""
import argparse
import itertools
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from repeat_projection import pair
from repeat_projection._source import geometry as geo


def peak():
    if sys.platform == "win32":
        import psutil  # Only for this benchmark on Windows.
        return int(psutil.Process().memory_info().peak_wset)
    import resource
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value * (1 if sys.platform == "darwin" else 1024))


def project_time(cam, inputs, repeats):
    elapsed = []
    for _ in range(repeats):
        start = perf_counter()
        result = cam.project(*inputs, min_margin=64.)
        elapsed.append(perf_counter()-start)
        count = int(result.valid.sum())
        del result
    return round(float(np.median(elapsed)), 8), count


def run():
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        geo.require(os.getenv(var) == "1", "please limit "+var)
    warm = peak()
    grid = np.linspace(-64., 64., 65)
    e = grid[None, None, None, :]
    n = (np.arange(-7, 8)[:, None]*256.+grid)[None, :, :, None]
    h = np.array([-11000., -1000., 0., 1000., 11000.])[:, None, None, None]
    batch = (e, n, h)
    count = np.broadcast(*batch).size
    subset = np.random.default_rng(271213).uniform(-1., 1., (512, 3))*[250., 2100., 11000.]
    rows = {}
    for site, epoch in itertools.product(("primary", "reserve"), "AB"):
        xyz = geo.world(*geo.coordinates(site, *subset[:, :2].T), subset[:, 2])
        start = perf_counter()
        with pair(site, epoch) as cameras:
            item = rows[site+"_"+epoch] = {"pair_s": round(perf_counter()-start, 6)}
            for pid, cam in cameras.items():
                raw = cam._exact
                raw.pose.cache_clear()
                start = perf_counter()
                expected = [geo.locate(raw, p) for p in xyz]
                scalar_time = perf_counter()-start
                geo.require(all(v is not None for v in expected), "bad scalar benchmark")
                cam.project(*subset.T, min_margin=64.)
                small, accepted = project_time(cam, subset.T, 9)
                elapsed, valid = project_time(cam, batch, 3)
                item[pid] = dict(scalar512_s=round(scalar_time, 8), batch512_s=small,
                                 same_input_ratio=round(scalar_time/small, 1),
                                 accepted512=accepted, grid_s=elapsed, accepted_grid=valid,
                                 grid_points_per_s=round(count/elapsed), table_bytes=cam.table_bytes)
            print(site, epoch, item, flush=True)
    return dict(grid_points_per_camera=count, after_import_peak_bytes=warm,
                process_peak_bytes=peak(), pairs=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    record = parser.parse_args().record
    data = run()
    print("Peak bytes", data["process_peak_bytes"])
    if record:
        with (HERE/"performance.json").open("x", encoding="ascii", newline="\n") as f:
            f.write(json.dumps(data, indent=2, allow_nan=False)+"\n")
