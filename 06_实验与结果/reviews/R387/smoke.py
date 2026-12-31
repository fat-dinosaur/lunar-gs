"""小型虚构相机与两幅人工灰度带，通过同一保存、重启、训练和复算路径。"""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import frozen as f
import evidence as e


def fake(folder, dest):
    need = f.need
    need(folder is None, "no real source")
    rng = np.random.default_rng(78)
    k = f.s.Stereo(160, 96, 280., 280., 80.125, 47.25, .15, 96.25)
    gray = rng.integers(0, 256, size=(2, 96, 160), dtype=np.uint8)
    D = np.full((24, 32), np.nan)
    D[::2, ::2] = rng.integers(13, 35, (12, 16))
    loss, old = np.zeros_like(gray, bool), np.zeros_like(gray, bool)
    loss[0, 32:56, 80:112] = True
    loss[1, 32:56, 60:120] = True
    old[0, 32:56, 80:112] = np.isfinite(D)
    y, x = np.nonzero(np.isfinite(D))
    old[1, y+32, np.rint(x+80+k.offset-D[y, x]).astype(int)] = True
    return k, gray, D, loss, old, dict(input_hashes={})


if __name__ == "__main__":
    test = np.full((384, 512), -3360, np.int16)
    test[0, :3] = [-16, 0, 4000]
    d = e.decode(test)
    f.need(np.isfinite(d).sum() == 3 and d[0, 0] > 0, "signed sentinel")
    test[0, 0] = -3361
    try:
        e.decode(test)
    except ValueError:
        pass
    else:
        raise AssertionError("out of range")
    e.CORE = (80, 32, 112, 56)
    e.source = fake
    f.STEPS = 2
    with TemporaryDirectory(dir=e.HERE) as tmp:
        root = Path(tmp)/"mock"
        f.run(None, root)
        manifest = f.e.load(root/"manifest.json")
        f.need(all(f.sha(root/name) == expected for name, expected in manifest["files"].items()),
               "synthetic archive")
        print("synthetic OK")
