"""E022. Verify the optional, prediction-only spatial pressure tables."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZipFile, ZipInfo, ZIP_STORED
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT/"05_算法代码/aperture_image"))
import verify_public as vp

ASSET = ROOT/"local/replication/E022/pressure22.zip"
PREDICTION = "aca14acd41a9745aae7ad39f9a9c6cb2646f9a59c422e6f284812c1cffe8c6e7"
JOB = "0be4145f22a8ce1adb541e0389f0ccf397745f24c184ae61d20a36e8794ae6c0"
FREEZE = "07c2622f1310f4908e1fb411854e842463d6cc8241af2534849c2cdd10fe6eb2"
NAMES = [f"{i:03d}/pressure.npz" for i in range(1, 365)]
need = vp.c.require


def sha(b):
    return sha256(b).hexdigest()


def pack():
    from tabular import put
    out = ROOT/"local/external/E022/image_run/out"
    rows = vp.c.read_seal(HERE/"sealed", PREDICTION)[1]
    data = BytesIO()
    with ZipFile(data, "w", ZIP_STORED) as z:
        for name, record in zip(NAMES, rows, strict=True):
            contents = vp.pressure(out, record)
            raw = (out/name).read_bytes()
            need(sha(raw) == record["files"]["pressure.npz"]["sha256"], "array binding")
            # Round-trip forbids additional members, comments and unrelated metadata.
            with np.load(BytesIO(raw), allow_pickle=False) as f:
                need(len(f.files) == 4 and set(f.files) == set(contents), "keys")
                with ZipFile(BytesIO(raw)) as inner:
                    export = np.savez if inner.infolist()[0].compress_type == ZIP_STORED else np.savez_compressed
                buffer = BytesIO()
                export(buffer, **{k: contents[k] for k in f.files})
                need(buffer.getvalue() == raw, "noncanonical pressure file")
            z.writestr(ZipInfo(name), raw)
    put(ASSET, data.getvalue())
    print(len(NAMES), ASSET.stat().st_size, sha(data.getvalue()))


def verify_asset(path, expected, rows):
    need(path.is_file() and path.stat().st_size < 40_000_000, "pressure archive")
    raw = path.read_bytes()
    need(sha(raw) == expected, "pressure archive identity")
    with ZipFile(BytesIO(raw)) as z:
        need(z.namelist() == NAMES and not z.comment, "member list")
        for name, r in zip(NAMES, rows, strict=True):
            info = z.getinfo(name)
            need(info.file_size < 2_000_000 and info.compress_type == ZIP_STORED, "member size")
            need(sha(z.read(name)) == r["files"]["pressure.npz"]["sha256"], "member identity")


if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parent))
    pack()
