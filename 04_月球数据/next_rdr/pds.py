"""PDS3 metadata and bounded HTTP contracts. No transport in this module."""
import csv
from dataclasses import dataclass
from datetime import datetime
from fractions import Fraction
from hashlib import sha256
from io import StringIO
import re

from custody import FRAME, HZ, Span, frames, need

BASE = "https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/"
INDEX = BASE + "index/rdrindex.tab"
FORMAT = BASE + "label/lolardr.fmt"
PINS = {
    INDEX: (26599300, "fd25dea6a9f8b4666cc0888d80dc09ae36d5bdb528c117b671a6577c9e4c3e3a"),
    FORMAT: (26916, "62855a2463d09e53a198cf06ccb22726d20ca5999a872da02bb93e290688505f"),
}
DE421 = "MEAN EARTH/POLAR AXIS OF DE421"


def utc(text):
    result = datetime.fromisoformat(text.strip().removesuffix("Z"))
    need(result.tzinfo is None, "UTC expected")
    return result


def pin(url, raw):
    need((len(raw), sha256(raw).hexdigest()) == PINS[url], "PDS snapshot mismatch")


@dataclass(frozen=True)
class Product:
    orbit: int
    stem: str
    start: datetime
    stop: datetime

    @property
    def name(self):
        return self.stem.split("/")[-1].upper()

    def url(self, ext):
        need(ext in ("lbl", "dat") and re.fullmatch(
            r"data/lola_rdr/lro_[a-z0-9_]+/lolardr_[0-9]{9}", self.stem), "PDS path")
        return BASE + self.stem + "." + ext


def locate(raw, windows):
    pin(INDEX, raw)
    bounds = {o: (next(iter(fs.values()))[0].utc, fs[max(fs)][0].utc)
              for o, fs in frames(windows).items()}
    result = {}
    for row in csv.reader(StringIO(raw.decode("ascii"))):
        path = row[1].strip()
        if "/LOLA_RDR/" not in path:
            continue
        t0, t1 = utc(row[9]), utc(row[10])
        for orbit, (first, last) in bounds.items():
            if t0 <= first <= last <= t1:
                need(orbit not in result, "ambiguous product")
                need(path.endswith((".LBL", ".DAT")), "PDS suffix")
                item = Product(orbit, path[:-4].lower(), t0, t1)
                item.url("lbl")
                result[orbit] = item
    need(result.keys() == bounds.keys() and len({p.name for p in result.values()}) == len(result),
         "missing or shared product")
    return result


def label(raw, product):
    pairs = re.findall(r"(?m)^[ \t]*([\^A-Z0-9_:]+)[ \t]*=[ \t]*([^\r\n]+)", raw.decode("ascii"))
    fields = {k: v.strip().strip("\"'").strip() for k, v in pairs}
    f = product.name + ".DAT"
    expected = {
        "PDS_VERSION_ID": "PDS3", "DATA_SET_ID": "LRO-L-LOLA-3-RDR-V1.0",
        "INSTRUMENT_ID": "LOLA", "TARGET_NAME": "MOON", "PRODUCT_TYPE": "RDR",
        "PRODUCT_ID": product.name + "_DAT", "FILE_NAME": f, "^TABLE": f,
        "RECORD_TYPE": "FIXED_LENGTH", "PRODUCT_VERSION_ID": "V1.04",
        "RECORD_BYTES": "256", "ROW_BYTES": "256", "COLUMNS": "66",
        "^STRUCTURE": "LOLARDR.FMT", "COORDINATE_SYSTEM_NAME": DE421,
        "ORBIT_NUMBER": str(product.orbit),
    }
    for k in (*expected, "FILE_RECORDS", "ROWS", "START_TIME", "STOP_TIME"):
        need(sum(a == k for a, b in pairs) == 1, "label cardinality " + k)
    for k, value in expected.items():
        need(fields[k] == value, "label mismatch " + k)
    need(utc(fields["START_TIME"]) == product.start < product.stop == utc(fields["STOP_TIME"]),
         "label time bounds")
    need(fields["FILE_RECORDS"] == fields["ROWS"] and fields["ROWS"].isdigit()
         and int(fields["ROWS"]) > 0, "label size")
    return int(fields["ROWS"])


def scan_plan(windows, products, fmt, labels):
    """Verify the whole batch, then derive a single span per pass from clock bounds."""
    pin(FORMAT, fmt)
    tracks = frames(windows)
    need(products.keys() == labels.keys() == tracks.keys(), "metadata coverage")
    scans = {}
    for o, fs in tracks.items():
        p = products[o]
        rows = label(labels[o], p)
        start, end = fs[min(fs)][0].utc, fs[max(fs)][0].utc
        need(p.orbit == o and p.start <= start <= end <= p.stop, "label association")
        elapsed = start - p.start
        anchor = elapsed.days * 86400 + elapsed.seconds + Fraction(elapsed.microseconds, 10**6)
        spread = Fraction(max(fs) - min(fs), HZ)
        lo = int(28 * anchor) - 640
        hi = int(28 * (anchor + spread)) + 140
        scans[o] = Span(o, p.name, rows, lo + 1, hi)
    return scans


def check_range(status, headers, span):
    """Validate a single exact Range response before any body read."""
    start, end = span.byte_range
    need(status == 206 and headers.get("Content-Encoding", "identity").lower() == "identity"
         and headers.get("Content-Range") == f"bytes {start}-{end}/{span.rows * FRAME}"
         and not headers.get("Content-Type", "").lower().startswith("multipart/")
         and int(headers.get("Content-Length", -1)) == end - start + 1
         and "Transfer-Encoding" not in headers, "range status, encoding, bounds or length")
