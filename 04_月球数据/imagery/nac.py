"""本批 NAC CDR 的零基读数接口，保留原始行列及单独掩膜。"""
import re
from pathlib import Path

import numpy as np

from fetch_nac import DATA, IDS

# 复现实测条带。起始行零基，各取 512 行，全宽，未翻转原上行/下行方向。
FIRST = {"M150361817": 19244, "M150368601": 21184, "M1129340193": 25856, "M1129347305": 25984}
HEIGHT = 512


def label(path):
    """只读本批固定长度、Image 在第 2 条记录的 NAC CDR。拒绝其它格式。"""
    with Path(path).open("rb") as stream:
        lead = stream.read(16384)
    m = re.search(rb"(?m)^END[ \t]*\r?\n", lead)
    if not m:
        raise ValueError(f"Missing PDS3 END in {path}")
    text = lead[:m.end()].decode("ascii")
    fields = {k: v.strip().strip('"') for k, v in re.findall(
        r"(?m)^[ \t]*([\^A-Z:_0-9]+)[ \t]*=[ \t]*([^\n\r]+)", text)}
    check = {"PDS_VERSION_ID": "PDS3", "DATA_SET_ID": "LRO-L-LROC-3-CDR-V1.0",
             "RECORD_TYPE": "FIXED_LENGTH", "PRODUCT_TYPE": "CDR", "SAMPLE_BITS": "16",
             "SAMPLE_TYPE": "LSB_INTEGER", "UNIT": "Scaled I/F", "LINE_SAMPLES": "5064",
             "RECORD_BYTES": "5064", "LINES": "52224", "LABEL_RECORDS": "1", "^IMAGE": "2",
             "CROSSTRACK_SUMMING": "1", "VALID_MINIMUM": "-32752", "NULL": "-32768"}
    for key, value in check.items():
        if fields.get(key) != value:
            raise ValueError(f"{path}: unsupported {key}={fields.get(key)}")
    if fields["PRODUCT_ID"] not in IDS or float(fields.get("OFFSET", 0)) != 0:
        raise ValueError(f"Unsupported product in {path}")
    return fields


def layout(meta):
    offset = (int(meta["^IMAGE"]) - 1) * int(meta["RECORD_BYTES"])
    shape = (int(meta["LINES"]), int(meta["LINE_SAMPLES"]))
    if int(meta["FILE_RECORDS"]) * int(meta["RECORD_BYTES"]) != offset + shape[0] * shape[1] * 2:
        raise ValueError("Inconsistent record dimensions")
    return offset, shape


def map_image(path):
    path = Path(path)
    meta = label(path)
    offset, shape = layout(meta)
    if path.stat().st_size != offset + shape[0] * shape[1] * 2:
        raise ValueError(f"Truncated or oversized file {path}")
    return np.memmap(path, dtype="<i2", mode="r", offset=offset, shape=shape), meta


def to_iof(dn, meta):
    a = np.asarray(dn).astype("float32")
    a[dn < int(meta["VALID_MINIMUM"])] = np.nan
    a *= float(meta["SCALING_FACTOR"])
    return a


def read_window(path, line, sample, height, width):
    """读取完整 IMG 内的指定窗口，返回 I/F、有效掩膜。左上角像元中心为 (0, 0)。"""
    image, meta = map_image(path)
    if (min(line, sample) < 0 or min(height, width) <= 0 or
            line + height > image.shape[0] or sample + width > image.shape[1]):
        raise ValueError("Window outside image")
    iof = to_iof(image[line:line+height, sample:sample+width], meta)
    return iof, np.isfinite(iof)


def strip_path(pid):
    if pid not in IDS:
        raise ValueError(pid)
    return DATA / f"{pid}.{FIRST[pid[:-2]]}.{HEIGHT}.raw"


def read_strip(pid):
    """读取缓存的整宽 CDR 条带，返回 I/F 和完整影像中的起始行。"""
    path = strip_path(pid)
    meta = label(DATA / f"{pid}.lbl")
    if meta["PRODUCT_ID"] != pid:
        raise ValueError(f"Mismatched strip label {pid}")
    shape = (HEIGHT, int(meta["LINE_SAMPLES"]))
    if path.stat().st_size != shape[0] * shape[1] * 2:
        raise ValueError(f"Wrong strip length {path}")
    return to_iof(np.fromfile(path, dtype="<i2").reshape(shape), meta), FIRST[pid[:-2]]
