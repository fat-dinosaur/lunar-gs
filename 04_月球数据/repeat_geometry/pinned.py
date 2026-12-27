"""Offline identities, never discover cameras or kernels in another experiment."""
import csv
from hashlib import file_digest, sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = ROOT / "local/repeat_geometry"
NAIF = "https://naif.jpl.nasa.gov/pub/naif/pds/data/lro-l-spice-6-v1.0/lrosp_1000/"
TABLE = NAIF + "index/checksum.tab"
FRAME = "MOON_ME_DE421"
R = 1_737_400.


def require(value, msg):
    if not value:
        raise ValueError(msg)


def digest(path, key="sha256"):
    require(path.is_file() and path.resolve() == path, "missing or linked " + path.name)
    with path.open("rb") as f:
        return file_digest(f, key).hexdigest()


def pinned(path, expected):
    data = path.read_bytes().replace(b"\r\n", b"\n")
    require(sha256(data).hexdigest() == expected, "source drift " + path.name)
    return data.decode("utf8")


def save(path, obj):
    text = json.dumps(obj, indent=2, ensure_ascii=True, allow_nan=False) + "\n"
    if path.exists():
        require(path.read_text("utf8") == text, "record changed " + path.name)
    else:
        with path.open("x", encoding="utf8", newline="\n") as f:
            f.write(text)


SOURCE = json.loads(pinned(HERE / "sources.json",
    "b90a5ae67b4f043ef0854908e6cfe8e7a090b91c60e99177966e62e9adcf18cd"))
COMMON = {r["file"]: r for r in csv.DictReader(pinned(HERE.parent / "next_orbit/inputs.csv",
    "dfbd0fda0c98557d05de7fc2ca9dc1c5434e36efa00e0bc0b06411b21b26c73f").splitlines())
    if r["solution"] == "both" and r["kind"] not in ("ck", "label")}
DAYS = list(dict.fromkeys(p["day"] for p in SOURCE["images"].values()))
KERNELS = SOURCE["kernels"]
FILES = {n: NAIF+"data/"+("spk/" if n.endswith(".bsp") else "ck/")+n
         for day in DAYS for n, _ in KERNELS[day].values()}
METADATA = {p+".xml": (i["url"], i["sha256"]) for p, i in SOURCE["images"].items()}
for group in KERNELS.values():
    for name, label_hash in group.values():
        METADATA[name.split(".")[0]+".lbl"] = (FILES[name].rsplit(".", 1)[0]+".lbl", label_hash)
METADATA["checksum.tab"] = (TABLE, SOURCE["index_sha256"])
require(len(COMMON) == 9 and len(FILES) == 12 and len(METADATA) == 21, "manifest")
require(CACHE.resolve() == CACHE, "cache must be local to this tree")


def archive():
    for name, (_, h) in METADATA.items():
        require(digest(CACHE/name) == h, "pinned metadata " + name)
    table = dict((file, h) for h, file in (r.split() for r in
                 (CACHE/"checksum.tab").read_text("ascii").splitlines() if r.strip()))
    expected = {}
    for name, url in FILES.items():
        key = url.removeprefix(NAIF)
        expected[name] = table[key]
        label = key.rsplit(".", 1)[0]+".lbl"
        path = CACHE/Path(label).name
        require(digest(path, "md5") == table[label] and name in path.read_text("ascii"), "label")
    for name, row in COMMON.items():
        require(digest(CACHE/name) == row["sha256"] and digest(CACHE/name, "md5") ==
                row["archive_md5"] == table[row["url"].removeprefix(NAIF)], "common kernel " + name)
    return expected
