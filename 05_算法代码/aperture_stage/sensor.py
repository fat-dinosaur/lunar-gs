"""E022: native CDR adapter. Importing this module never opens a product or a job."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
IMAGE_CODE = HERE.parent/"aperture_image"
if str(IMAGE_CODE) not in sys.path:
    sys.path.insert(0, str(IMAGE_CODE))

if ROOT.parts[-4:] == ("local", "external", "E022", "image_run"):
    if __package__:
        from . import prediction_stage as _stage
    else:
        import prediction_stage as _stage
    if Path(_stage.__file__).resolve() != HERE/"prediction_stage.py" or _stage.ROOT != ROOT:
        raise ImportError("wrong stage sensor binding")
    _stage.prepare_sensor()

PIDS = ("M1098408548RC", "M1098422839RC")
HEIGHT, WIDTH, HALF = 52224, 5064, 200
SCIENCE = (24, 5024)
SCALE = 3.05185094759972e-05
VALID_MINIMUM = -32752


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


@contextmanager
def main_pair(rt, spice):
    """Check the main solution even on a worker that only verifies resumed cases."""
    require(tuple(rt.PIDS) == PIDS and spice.ktotal("ALL") == 0, "require empty E022 kernel pool")
    try:
        with rt.pair() as cams:
            require(spice.ktotal("ALL") == 12 and tuple(cams) == PIDS and
                    (cams.solution, cams.timing, cams.bus, cams.head, cams.engine) ==
                    ("grail", "pds3", "v02", "v07", "cspice"), "wrong E022 camera context")
            yield cams
    finally:
        require(spice.ktotal("ALL") == 0, "camera context was not closed")


def to_if(dn):
    require(dn.dtype == np.dtype("<i2") and dn.ndim == 2 and dn.shape[1] == WIDTH,
            "expected unflipped signed LSB CDR")
    keep = dn >= VALID_MINIMUM
    keep[:, :SCIENCE[0]] = False
    keep[:, SCIENCE[1]:] = False
    return np.where(keep, dn.astype(float)*SCALE, np.nan).astype(np.float32)


def _header(pid, raw, expected):
    require(pid in PIDS and len(raw) == WIDTH and raw.rstrip().endswith(b"\nEND")
            and hashlib.sha256(raw).hexdigest() == expected, "wrong PDS3 header")
    meta = {}
    for key, value in re.findall(r"^[ \t]*([A-Z0-9_:^]+)[ \t]*=[ \t]*([^\r\n]+)", raw.decode("ascii"), re.M):
        require(key not in meta, "duplicate PDS3 field")
        meta[key] = value.strip().strip('"')
    fixed = {"PRODUCT_ID": pid, "PRODUCT_VERSION_ID": "v1.9", "PRODUCT_TYPE": "CDR",
             "FRAME_ID": "RIGHT", "ORBIT_NUMBER": str((14225, 14227)[PIDS.index(pid)]),
             "LINE_EXPOSURE_DURATION": "0.422933 <ms>", "CROSSTRACK_SUMMING": "1", "DATA_QUALITY_ID": "0", "RECORD_BYTES": str(WIDTH),
             "LABEL_RECORDS": "1", "^IMAGE": "2", "LINES": str(HEIGHT), "LINE_SAMPLES": str(WIDTH),
             "SAMPLE_TYPE": "LSB_INTEGER", "SAMPLE_BITS": "16", "NULL": "-32768",
             "VALID_MINIMUM": str(VALID_MINIMUM)}
    require(all(meta.get(k) == v for k, v in fixed.items()) and float(meta["SCALING_FACTOR"]) == SCALE,
            "right CDR format or calibration mismatch")


def images(rt, job_sha256):
    """The only on-disk entry. Verify the complete isolated job before either memory map."""
    if __package__:
        from . import prediction_stage as stage
    else:
        import prediction_stage as stage
    require(Path(stage.__file__).resolve() == HERE/"prediction_stage.py" and stage.ROOT == ROOT
            and ROOT.parts[-4:] == tuple(stage.JOB.split("/")), "isolated job only")
    job = stage.check_stage(job_sha256, for_prediction=True)
    require(tuple(rt.PIDS) == PIDS and Path(rt.__file__).resolve() == ROOT/"04_月球数据/eimmart_orbit/runtime.py",
            "unexpected camera runtime")
    rows = json.loads((ROOT/"04_月球数据/eimmart_images/products.json").read_bytes())
    require(tuple(row["id"] for row in rows) == PIDS, "product order")
    paths = []
    for pid, row in zip(PIDS, rows, strict=True):
        name = f"local/eimmart_images/{pid}.IMG"
        path = ROOT/name
        require(job["assets"][name] == row["image_sha256"] and
                job["assets"][f"local/eimmart_orbit/{pid}.xml"] == row["label_sha256"] and
                job["assets"][f"local/eimmart_orbit/{pid}.lbl"] == row["header_sha256"]
                and path.stat().st_size == row["bytes"] == WIDTH*(1+2*HEIGHT), "incorrect CDR bindings")
        with path.open("rb") as f:
            _header(pid, f.read(WIDTH), row["header_sha256"])
        paths.append(path)
    return [np.memmap(path, mode="r", dtype="<i2", offset=WIDTH, shape=(HEIGHT, WIDTH)) for path in paths]


def geometry(cams, model, position):
    require(tuple(model.rt.PIDS) == PIDS, "unexpected right-camera pair")
    projected = model.rt.project(cams, position["lon_E"], position["lat_N"])
    require(set(projected) == set(PIDS), "missing or extra projection")
    offsets = []
    for pid in PIDS:
        p = projected[pid]
        require(p["inside"] and tuple(cams[pid].span) == SCIENCE and
                SCIENCE[0]-.5 <= p["sample"] < SCIENCE[1]-.5 and np.isfinite(p["line"]),
                "invalid zero-height projection")
        top = int(np.rint(p["line"]))-HALF
        require(0 <= top <= HEIGHT-2*HALF, "truncated native strip")
        offsets.append(top)
    return dict(zero_height=projected, line0=offsets)


def native(cams, model, position, pair):
    top = geometry(cams, model, position)["line0"]
    require(len(pair) == 2 and all(x.shape == (HEIGHT, WIDTH) for x in pair), "unexpected image geometry")
    return tuple(model.Strip(to_if(img[start:start+2*HALF]), start)
                 for start, img in zip(top, pair, strict=True))


def describe(cams, model, station, strips):
    from delivery import identify
    require(Path(sys.modules["delivery"].__file__).resolve() == IMAGE_CODE/"delivery.py", "wrong delivery module")
    geo = geometry(cams, model, station)
    require(len(strips) == 2 and all(x.top == first and x.left == 0 and
            x.data.shape == (2*HALF, WIDTH) and x.data.dtype == np.float32
            for x, first in zip(strips, geo["line0"], strict=True)), "wrong strip origin or layout")
    return dict(**geo, actual_line0=[x.top for x in strips],
                finite=[int(np.isfinite(x.data).sum()) for x in strips],
                strip_sha256=[identify(x.data) for x in strips])
