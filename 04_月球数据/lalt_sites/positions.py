"""Confirm UT, longitude and latitude only. No non-coordinate data columns."""
from datetime import datetime
import json
import math
import re

import numpy as np
from shapely.geometry import Point, shape

from fetch import CACHE, JAXA, fetch
from screen import daily, ecef, project


def label(date):
    if not re.fullmatch("200[78][0-9]{4}", date):
        raise ValueError("invalid day")
    stem = "LALT_LGT_TS_"+date
    base = JAXA+date+"/data/"+stem
    text = fetch(date+".lbl", base+".lbl", cap=20_000).decode("ascii")
    if not (re.search(r'^RECORD_BYTES\s*=\s*162\s*$', text, re.M) and
            re.search(r'^\^TABLE\s*=\s*\("'+stem+r'\.TAB", 163 <BYTES>\)', text, re.M)):
        raise ValueError("wrong table layout")
    for name, start, width in (("UT", 11, 24), ("LONGITUDE", 35, 12), ("LATITUDE", 47, 12)):
        part = re.search(r'NAME\s*=\s*"'+name+r'"([^"]*?)FORMAT', text).group(1)
        if not (re.search(fr"START_BYTE\s*=\s*{start}\s*$", part, re.M)
                and re.search(fr"BYTES\s*=\s*{width}\s*$", part, re.M)):
            raise ValueError("wrong metadata layout")
    return base+".TAB", int(re.search(r"^ROWS\s*=\s*(\d+)", text, re.M).group(1))


def position(date, row):
    url, rows = label(date)
    if not 1 <= row <= rows:
        raise ValueError("row out of bounds")
    raw = fetch(f"{date}_{row}.utxy", url, coord=row)
    if len(raw) != 48:
        raise ValueError("incomplete metadata")
    ut = raw[:24].decode("ascii").strip()
    lon, lat = float(raw[24:36]), float(raw[36:48])
    if not (0. <= lon <= 360. and -90 <= lat <= 90):
        raise ValueError("invalid coordinates")
    return dict(day=date, row=row, utc=ut, lon=lon, lat=lat)
