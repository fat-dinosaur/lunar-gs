"""E014-C. Exact derivative-only pressure tables, kept outside public Git history."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_STORED
import sys

from lunargs.records import ROOT, EX, digest, read_json
sys.path.insert(0,str(ROOT/"05_算法代码"))
from jackson_image.contract import require, sha
from jackson_score.lock import SEAL, put
from jackson_score.population import public

HERE=Path(__file__).resolve().parent
ASSET=ROOT/"local/replication/E014/pressure14.zip"
KEYS=[f"{i:03d}" for i in range(1,437)]
NAMES=[k+"/pressure.npz" for k in KEYS]


def rows():
    return public(SEAL,(HERE/"prediction.sha256").read_text("ascii").strip())[1]


def pack():
    import numpy as np
    from jackson_shift.inputs import _read
    src=ROOT/"local/external/E014/image_run/out"
    data=BytesIO()
    with ZipFile(data,"w",ZIP_STORED) as archive:
        for key,name,row in zip(KEYS,NAMES,rows(),strict=True):
            cert=row["files"]["pressure.npz"]
            _read(src,key,cert,[s["key"] for s in row["spots"]])
            raw=(src/name).read_bytes()
            require(sha(raw)==cert["sha256"],"unexpected file")
            # Ensure that even container metadata consists only of the four named arrays.
            other=BytesIO()
            with np.load(BytesIO(raw),allow_pickle=False) as f:
                require(set(f.files)=={"key","axis_m","disc_m","full"},"foreign content")
                exporter=np.savez_compressed if is_compressed(raw) else np.savez
                exporter(other,**{k:f[k] for k in f.files})
            require(other.getvalue()==raw,"other metadata or different numpy version")
            archive.writestr(ZipInfo(name),raw)
    put(ASSET,data.getvalue())
    print(ASSET.name,ASSET.stat().st_size,digest(ASSET))


def is_compressed(raw):
    with ZipFile(BytesIO(raw)) as f:
        return f.infolist()[0].compress_type!=ZIP_STORED


def unpack(folder,expected):
    require(ASSET.is_file() and ASSET.stat().st_size<25_000_000 and
            digest(ASSET)==expected,"pressure release identity")
    folder.mkdir(exist_ok=False)
    with ZipFile(ASSET) as f:
        require(f.namelist()==NAMES,"incorrect table list")
        for name,r in zip(NAMES,rows(),strict=True):
            require(f.getinfo(name).file_size<2_000_000,"too large")
            raw=f.read(name)
            require(sha(raw)==r["files"]["pressure.npz"]["sha256"],"receipt mismatch")
            put(folder/name,raw)


if __name__=="__main__":
    pack()
