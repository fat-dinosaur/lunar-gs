"""Synthetic resource proxy only. No benchmark or actual field."""
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from common import HERE, alg, cache, field, peak, export, save
from test386 import sample, atom


def main():
    rng = np.random.default_rng(13786)
    c = field.Rig(1281, 385, 1240., 1230., 640., 192., .72)
    n = 13600
    old = sample(c, rng, n)
    # Cover the disparity band. Preserve positive old physical axes in pixel units.
    xyz = old['xyz']
    scale = c.fx*c.base/rng.uniform(48., 396., n)/xyz[:, 2]
    old['xyz'] = (xyz*scale[:, None]).astype('f4')
    old['scale'] = (old['scale']*scale[:, None]).astype('f4')
    idx = cache.build(c, old)
    atoms = [atom(idx, 470+95*j, 50+80*(j%4), 60.+41*j, 2., .88, .94)
             for j in range(8)]
    del idx
    images = cache.render(c, alg.append(old, atoms))
    start = time.perf_counter()
    updated, trace = alg.insert(c, images, old, bounds=(48., 396.), budget=8)
    rt = time.perf_counter()-start
    with TemporaryDirectory(dir=HERE) as t:
        reloaded = export(Path(t)/'sample.npz', updated)
        frame = cache.render(c, reloaded)
    assert np.isfinite(frame).all() and len(trace['grids']) == 8
    result = dict(artificial_only=True, old=n, anchors=len(trace['grids']),
                  proposed=trace['proposed'], events=trace['events'], added=len(updated['id'])-n,
                  bytes_index=trace['index_bytes'], peak_process_bytes=peak(),
                  seconds=rt, stages_seconds=trace['seconds'],
                  seconds_including_reload_render=time.perf_counter()-start)
    print(result)
    if len(sys.argv) == 2:
        save(Path(sys.argv[1]), result)


if __name__ == '__main__':
    main()
