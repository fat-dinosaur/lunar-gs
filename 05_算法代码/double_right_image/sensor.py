"""Raw right-head CDR adapter. The only image bindings are the two staged products."""
import json
import numpy as np

import contract as c
from delivery import identify

HEIGHT, WIDTH, HALF = 52224, 5064, 200
SCIENCE = (24, 5024)
SCALE = 3.05185094759972e-05
VALID_MINIMUM = -32752


def to_if(dn):
    c.require(dn.dtype == np.dtype("<i2") and dn.ndim == 2 and dn.shape[1] == WIDTH,
              "incorrect signed LSB CDR")
    keep = dn >= VALID_MINIMUM
    keep[:, :SCIENCE[0]] = False
    keep[:, SCIENCE[1]:] = False
    return np.where(keep, dn.astype(float)*SCALE, np.nan).astype(np.float32)


def images(rt, job_sha256):
    # Even a direct programmatic call must be inside the admitted copy-only job.
    from prediction_stage import JOB, check_stage
    c.require(c.ROOT.parts[-4:] == tuple(JOB.split("/")), "staged images only")
    check_stage(job_sha256, for_prediction=True)
    info = json.loads((c.ROOT/"04_月球数据/lunokhod_images/products.json").read_bytes())
    c.require(tuple(x["id"] for x in info) == c.PIDS == rt.PIDS, "wrong right-camera products")
    pair = []
    for pid, row in zip(c.PIDS, info, strict=True):
        path = c.ROOT/"local/lunokhod_images"/(pid+".IMG")
        label = rt.parsed(pid)
        c.require(path.stat().st_size == row["bytes"] == WIDTH*(1+2*HEIGHT) and
                  c.file_digest(rt.CACHE/(pid+".xml")) == row["label_sha256"] and
                  float(label["SCALING_FACTOR"]) == SCALE and int(label["NULL"]) == -32768 and
                  int(label["VALID_MINIMUM"]) == VALID_MINIMUM, "right CDR label mismatch")
        with path.open("rb") as f:
            c.require(c.sha(f.read(WIDTH)) == label["label_sha256"], "PDS3 header mismatch")
        pair.append(np.memmap(path, mode="r", dtype="<i2", offset=WIDTH, shape=(HEIGHT, WIDTH)))
    return pair


def geometry(cams, model, position):
    projected = model.rt.project(cams, position["lon_E"], position["lat_N"])
    offsets = []
    for pid in c.PIDS:
        item = projected[pid]
        c.require(item["inside"] and tuple(cams[pid].span) == SCIENCE, "unexpected h0 geometry")
        top = int(np.rint(item["line"]))-HALF
        c.require(0 <= top <= HEIGHT-2*HALF, "unexpected truncated window")
        offsets.append(top)
    return dict(zero_height=projected, line0=offsets)


def native(cams, model, position, pair):
    top = geometry(cams, model, position)["line0"]
    return tuple(model.Strip(to_if(img[start:start+2*HALF]), start)
                 for start, img in zip(top, pair, strict=True))


def describe(cams, model, station, strips):
    return dict(**geometry(cams, model, station), actual_line0=[x.top for x in strips],
                finite=[int(np.isfinite(x.data).sum()) for x in strips],
                strip_sha256=[identify(x.data) for x in strips])
