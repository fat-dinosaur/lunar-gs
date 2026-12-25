"""Reopen every recorded tile, assert identity, and measure unscreened development texture."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from gb_cache import open_saved
from gb_context import PIDS, PRIMARY, TileRejected
from gb_search import zncc
from gb_tiles import grid_to_moon, moon_to_grid
from freeze_gb import HERE, centres


def edges(images):
    # Development diagnostics only. Small rectified patches, including ambiguous matches.
    records = []
    for row in (6, 57):
        for col in (16, 32, 47):
            a = images[0, row-4:row+5, col-4:col+5].ravel().astype(float)
            target = images[1, row-6:row+7, col-16:col+17]
            b = np.lib.stride_tricks.sliding_window_view(target, (9, 9)).reshape(5, 25, 81)
            ncc = zncc(np.broadcast_to(a, b.shape), b.astype(float))
            i, j = np.unravel_index(ncc.argmax(), ncc.shape)
            records.append(dict(row=row, col=col, dx_px=int(j)-12, dy_px=int(i)-2,
                                ncc=float(ncc[i, j]), row_ncc=float(ncc[2].max())))
    return records


def check(local, shared):
    counts, diag_counts, logs, times = Counter(), Counter(), {}, []
    st = perf_counter()
    with open_saved(local, shared=shared) as reader:
        start_s = perf_counter()-st
        for site in centres():
            pos = site["lon_deg"], site["lat_deg"]
            key = site["id"]
            try:
                t = perf_counter()
                pair, image, model, d = reader.read(*pos)
                times.append(perf_counter()-t)
                counts["ok"] += 1
            except TileRejected as exc:
                counts[exc.code] += 1
                continue
            crh = [[0., 0., -12.], [31.5, 31.5, 0.], [63., 63., 12.]]
            moon = grid_to_moon(pair, model, crh)
            np.testing.assert_allclose(moon_to_grid(pair, model, moon), crh, rtol=0, atol=1e-8)
            assert tuple(model["pids"]) == PRIMARY and d["role"] == "development"
            logs[key] = edges(image)
        assert set(reader.img) == set(PRIMARY)
        for site in centres():
            if site["id"] not in logs:
                continue
            pos = site["lon_deg"], site["lat_deg"]
            try:
                pair, image, model, d = reader.read_2010(*pos)
                assert model["height_m"] == reader.locate(*pos)["height_m"]
                assert model["line_shifts_px"] == [0, 0]
                diag_counts["ok"] += 1
            except TileRejected as exc:
                diag_counts[exc.code] += 1
        assert set(reader.img) == set(PIDS)
    assert sum(counts.values()) == 35 and sum(diag_counts.values()) == counts["ok"]
    output = dict(primary=counts, diagnostic_2010=diag_counts, edge_samples=logs)
    print(counts, diag_counts, "startup", start_s, "read median", np.median(times),
          "read total", sum(times), "seconds")
    return (json.dumps(output, sort_keys=True, separators=(",", ":"))+"\n").encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, default=Path("local"))
    parser.add_argument("--shared", type=Path, default=Path("."))
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = check(args.local, args.shared)
    path = HERE/"replay.json"
    if args.write:
        path.write_bytes(result)
    elif path.read_bytes() != result:
        raise ValueError("cached replay differs")
