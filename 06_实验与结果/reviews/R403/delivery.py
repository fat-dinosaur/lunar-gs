"""R403 封存读出。只读预测锁，每个槽位始终以出生 ID 标识。"""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
SHAPE = (384, 512)
CROP = np.s_[34:418, 1184:1696]


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Archive:
    def __init__(self, root):
        self.root = Path(root)
        sig = HERE/"predictions.json"
        if digest(sig) != digest(self.root/"predictions.json"):
            raise ValueError("prediction seal")
        self.doc = json.loads(sig.read_text(encoding="utf8"))
        self.ready = self.config("ready.json")
        self.cam = self.config("camera.json")["camera"]

    def path(self, name):
        p = self.root/name
        if name not in self.doc["files"] or not p.resolve().is_relative_to(self.root.resolve()):
            raise KeyError("outside prediction list")
        if digest(p) != self.doc["files"][name]:
            raise ValueError("digest "+name)
        return p

    def config(self, name):
        return json.loads(self.path(name).read_text(encoding="utf8"))

    def arrays(self, name):
        with np.load(self.path(name), allow_pickle=False) as data:
            return dict(data.items())

    def left(self, role, block=None):
        """block=None 读某个 R401 实际设备初态；block=0 或 1 读该训练方法末态。"""
        if block is None:
            if role not in self.ready["roles"]:
                raise KeyError("initial role")
            stem, origin = role+"/initial", role
        else:
            where = f"b{block}/{role}"
            if not self.doc["runs"].get(where):
                raise KeyError("incomplete run")
            origin = self.config(where+"/complete.json")["origin"]
            stem = where+"/final"
        f = self.arrays(stem+".npz")
        eye = self.arrays(stem+"_left.npz")
        source = self.arrays(origin+"/direct.npz")
        ids = f["id"]
        mask = np.isfinite(source["D"])
        if not np.array_equal(ids, np.flatnonzero(mask)):
            raise ValueError("slot identity")
        x, y, z = f["xyz"].astype(float).T
        k = self.cam
        uvD = np.column_stack((x*k["fx"]/z+k["cx"], y*k["fy"]/z+k["cy"], k["fx"]*k["base"]/z))
        chart = np.full(SHAPE+(3,), np.nan)
        chart[mask] = uvD
        center = np.full(SHAPE, np.nan)
        center[mask] = z
        return dict(source_z=source["z"], source_D=source["D"], center_z=center,
                    center_uvD=chart, image=eye["image"][CROP], alpha=eye["alpha"][CROP],
                    render_z=eye["z"][CROP], source_code=source["source"])


if __name__ == "__main__":
    archive = Archive(sys.argv[1])
    tests = [(role, None) for role in archive.ready["roles"]]
    tests += [(key.split("/")[1], int(key[1])) for key in archive.doc["runs"] if archive.doc["runs"][key]]
    for job, block in tests:
        q = archive.left(job, block)
        if any(x.shape[:2] != SHAPE for x in q.values()):
            raise ValueError("size")
        if not np.array_equal(q["render_z"] > 0, q["alpha"] > 1.e-6):
            raise ValueError("read mask")
        if block is None and not np.allclose(q["center_uvD"][:, :, 2], q["source_D"],
                                             atol=.002, rtol=0., equal_nan=True):
            raise ValueError("direct disparity")
    print("checked left contract", len(tests))
