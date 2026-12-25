"""复核 60 个 RDR 窗口的来源。下载、解码固定清单不依赖这些索引。"""
import csv
import math
from datetime import datetime
from xml.etree import ElementTree as ET

from lola import CACHE, HERE

MONTHS = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()


def utc(parts):
    year, month, day, hms = parts
    return datetime(int(year), MONTHS.index(month)+1, int(day), *map(int, hms.split(":")))


def locate():
    with (CACHE / "rdrindex.tab").open() as f:
        files = {}
        for row in csv.reader(f):
            if "/LOLA_RDR/" in row[1]:
                stem = row[1].strip().split("/", 2)[-1].lower()[:-4]
                files[stem] = datetime.fromisoformat(row[9].strip())
    footprints = {int(p.findtext("Start_orbit_number")): p
                  for p in ET.parse(CACHE / "odefull.xml").iter("Product")}
    for line in (CACHE / "lro_v68.nrb").read_text().splitlines()[2:]:
        x = line.split()
        if len(x) != 16:
            continue
        orbit, sun, lon = int(x[0]), float(x[-6]), float(x[-4])
        asc_time = utc(x[1:5])
        if orbit in footprints:
            source = "ODE"
            p = footprints[orbit]
            asc = float(p.findtext("Start_longitude")) < 90
            stem = p.findtext("External_url").split("/LOLA_RDR/")[-1].lower()[:-4]
        else:
            source = "NAIF"
            asc = 23.32 <= lon <= 23.56
            if not (asc or 203.86 <= lon <= 204.09):
                continue
            if asc_time.year < 2013 or math.cos(math.radians(sun-lon+(0 if asc else 180))) <= .12:
                continue
            stem = min(files, key=lambda k: abs((files[k]-asc_time).total_seconds()))
        if abs((files[stem]-asc_time).total_seconds()) > 60:
            raise ValueError("Check time match on orbit " + str(orbit))
        # GDS 命中的三个降轨优先复用首次按 MET 定位的窗口。其余降轨按节点时间定位。
        initial = {1557: 93200, 5729: 93200, 10942: 92800}
        if asc or orbit in initial:
            start, count = initial.get(orbit, 0), 1280
        else:
            elapsed = (utc(x[6:10])-files[stem]).total_seconds()
            start, count = int(elapsed*28)-1180, 1640
        yield orbit, source, "A" if asc else "D", stem, start+1, count


if __name__ == "__main__":
    with (HERE / "manifest.csv").open() as inp:
        expected = [(int(o["orbit"]), o["source"], o["node"], o["stem"],
                     int(o["first_record"]), int(o["records"])) for o in csv.DictReader(inp)]
    result = list(locate())
    if expected != result:
        raise ValueError("Review candidate change: " + str(set(expected) ^ set(result)))
    print(len(result), "RDR windows reproduced")
