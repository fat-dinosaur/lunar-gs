"""Bind the two frozen Git commits. Never open a different worktree or projected cache."""
from collections import defaultdict
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess

from custody import HZ, Point, Window, e7, frames, need
from pds import utc

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOCAL = ROOT / "local/next_rdr"
NOMINATION = "4d0dadbdf5dc45fcfbf87e7713f20e7bcdaffc65"
CHECK = "1f2d567ba6148aed305ac1638f046cd35f04de30"
ORBITS = (876, 1216, 1911, 2432, 2954, 3475, 3997, 4518, 5388, 5561, 6431, 7474, 8169,
          10079, 10254, 10949)
SOURCES = {"audit.json": NOMINATION, "centers.csv": NOMINATION, "spots.csv": NOMINATION,
           "clock_check/clock_flags.csv": CHECK, "clock_check/summary.json": CHECK}


def digest(raw):
    return sha256(raw).hexdigest()


def git_show(name):
    obj = SOURCES[name] + ":04_月球数据/next_region/" + name
    return subprocess.check_output(["git", "show", obj], cwd=ROOT)


def table(raw):
    return list(csv.DictReader(StringIO(raw.decode("ascii"))))


def contract():
    src = {k: git_show(k) for k in SOURCES}
    sel = json.loads(src["audit.json"])["selection"]
    summary = json.loads(src["clock_check/summary.json"])
    need(sel["site"] == "JACKSONPK01" and sel["side"] == "RR" and tuple(sel["orbits"]) == ORBITS
         and sel["windows"] == 436 and sel["spots"] == 3148, "geometry lock")
    need(summary["source_commit"] == NOMINATION and digest(src["spots.csv"]) == summary["inputs"][0]["sha256"]
         and digest(src["clock_check/clock_flags.csv"]) == summary["output"]["sha256"], "clock proof")
    spots = table(src["spots.csv"])
    flags = table(src["clock_check/clock_flags.csv"])
    need(len(spots) == len(flags) == 3148 and
         digest("".join(x["clock_key"] + "\n" for x in spots).encode()) == summary["key_sha256_lf"],
         "ordered clock set")
    windows = []
    groups = defaultdict(list)
    for x, y in zip(spots, flags, strict=True):
        o, m, t, i = map(int, x["clock_key"].split("/"))
        oo, seq, ii = map(int, x["local_id"].split("/"))
        need(x["clock_key"] == y["clock_key"] == f"{o}/{m}/{t}/{i}" and (o, i) == (oo, ii)
             and x["local_id"] == f"{o}/{seq}/{i}", "identifier mismatch")
        groups[x["window"]].append(Point(x["window"], o, seq, utc(x["utc"]), m, t, i,
                                         e7(x["lon_e"]), e7(x["lat_n"]), int(y["flag"]), float(y["off"])))
    for c in table(src["centers.csv"]):
        o, first, count = (int(c[k]) for k in ("orbit", "first_seq", "frames"))
        site = c["window"]
        need(site == f"{o}-{first}-{count}" and site in groups, "unknown window")
        windows.append(Window(site, o, first, count, tuple(groups.pop(site))))
    tracks = frames(windows)
    need(not groups and tuple(tracks) == ORBITS and len(windows) == 436
         and sum(map(len, tracks.values())) == 1015, "incomplete geometry")
    lock = dict(trial="E014", site=sel["site"], side=sel["side"], orbits=list(tracks),
                windows=len(windows), frames=sum(map(len, tracks.values())), spots=len(spots),
                source_root="04_月球数据/next_region", sources={
                    name: dict(commit=SOURCES[name], bytes=len(raw), sha256_lf=digest(raw))
                    for name, raw in src.items()})
    return tuple(windows), lock


if __name__ == "__main__":
    selection, info = contract()
    print(json.dumps(info, indent=2))
    for orbit, fs in frames(selection).items():
        print(orbit, len(fs), "seconds", round((max(fs)-min(fs))/HZ, 5))
