"""Image-only PDS3 adapter for the two registered NACs. No altimeter interface."""
import csv
import io

import numpy as np
from model import DATA, orbit
from storage import ROOT, digest, load, sha
from strips import Strip

COUNT = 154
HEIGHT = 52224
WIDTH = 5064
HALF = 200
SCALE = 3.05185094759972e-05
MIN_DN = -32752
SCIENCE = (40, 5040)
INDEX = DATA/"lalt_orbit/track_windows.csv"


def positions():
    """Bind the five permitted fields in their published order."""
    content = INDEX.read_bytes().replace(b"\r\n", b"\n")
    if sha(content) != "f16b15aecea0ec26d6bba1ae89506db544d64200007f96ea3db3ed733292ae1f":
        raise ValueError("position digest")
    roster = []
    for r in csv.DictReader(io.StringIO(content.decode("utf-8"))):
        roster.append({k: r[k] for k in ("date", "row", "utc", "lon_E", "lat_N")})
    expected = [("20080312", 47475, 53), ("20080629", 70366, 53), ("20080326", 16923, 48)]
    addresses = [(day, str(start+i)) for day, start, n in expected for i in range(n)]
    if [(r["date"], r["row"]) for r in roster] != addresses or len(roster) != COUNT:
        raise ValueError("position list")
    return roster


def to_if(dn):
    if dn.dtype != np.dtype("<i2") or dn.ndim != 2 or dn.shape[1] != WIDTH:
        raise ValueError("raw DN layout")
    valid = dn >= MIN_DN
    valid[:, :SCIENCE[0]] = False
    valid[:, SCIENCE[1]:] = False
    return np.where(valid, dn.astype(np.float64)*SCALE, np.nan).astype(np.float32)


def load_images():
    spec = load(DATA/"lalt_images/products.json")
    if tuple(row["id"] for row in spec) != tuple(orbit.PIDS):
        raise ValueError("sensor inventory")
    result = []
    for info in spec:
        pid = info["id"]
        img = ROOT/"local/lalt_images"/(pid+".IMG")
        label = orbit.parsed(pid)
        if (img.stat().st_size != info["bytes"] or img.stat().st_size != WIDTH*(1+2*HEIGHT)
                or digest(img) != info["image_sha256"] or float(label["SCALING_FACTOR"]) != SCALE
                or int(label["VALID_MINIMUM"]) != MIN_DN or int(label["NULL"]) != -32768
                or digest(orbit.CACHE/(pid+".xml")) != info["label_sha256"]):
            raise ValueError("CDR identity or metadata")
        with img.open("rb") as f:
            if sha(f.read(WIDTH)) != label["label_sha256"]:
                raise ValueError("embedded PDS3 header")
        result.append(np.memmap(img, mode="r", dtype="<i2", offset=WIDTH, shape=(HEIGHT, WIDTH)))
    return result


def strips_at(cams, lon, lat, images):
    world = orbit.world(lon, lat)
    strips = []
    for pid, img in zip(orbit.PIDS, images, strict=True):
        cam = cams[pid]
        sample, line = cam.project(world)
        top = int(np.rint(line))-HALF
        if (not cam.inside(sample, line) or top < 0 or top+2*HALF > cam.nl
                or tuple(cam.span) != SCIENCE):
            raise ValueError("unexpected h=0 geometry or strip truncation")
        strips.append(Strip(to_if(img[top:top+2*HALF]), top))
    return tuple(strips)
