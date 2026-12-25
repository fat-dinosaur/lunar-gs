"""Fixed, public E008 tables only. No science samples, file discovery or downloading."""
import csv
from datetime import datetime
from fractions import Fraction
from hashlib import sha256
import io
import json
from pathlib import Path
from typing import NamedTuple

from lunokhod_rdr import freeze, score_memory


ROOT = Path(__file__).resolve().parents[1]
RDR = ROOT / "lunokhod_rdr"
ORBIT_IDS = (1028, 1723, 2593, 5200, 6243, 7460, 8155, 8850)
PINS = {
    "protocol.json": "a59ae25046c8d8b25e23d8be15c4ccac8eeda7e93c7532131d5a5165eb610024",
    "audit.json": "cdd5096901b3cc004c7b9ab92dcd9e2c65ff5a3686add3b4ac6459a8c39034ae",
    "freeze.py": "73332445af2be08e6b3a0f441c3708002aab9be6385a321b36c8942706f7c375",
    "score_memory.py": "e3c842e5194d25ad1c4029e3ed8b96741bcb004eac7b7376c461eb41b5d791c4",
    "edges.csv": "e053ec847e5f4020cac2e14a908eab03b7b14456de7690a44c6bbac2ad3970df",
}


class Spot(NamedTuple):
    key: str
    site: str
    base: int
    spot: int
    met: int
    tick: int
    lon_e7: int
    lat_e7: int


class Window(NamedTuple):
    name: str
    size: int
    digest: str
    spots: tuple[Spot, ...]


class Edge(NamedTuple):
    kind: str
    a: str
    b: str
    inv_weight: int


class Plan(NamedTuple):
    source_id: str
    windows: tuple[Window, ...]
    edges: tuple[Edge, ...]

    def keys(self):
        return tuple(p.key for w in self.windows for p in w.spots)


def canonical(value):
    return json.dumps(value, ensure_ascii=True, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("ascii")


def digest(value):
    return sha256(canonical(value)).hexdigest()


def checked(path, expected):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    freeze.need(sha256(raw).hexdigest() == expected, "public metadata drift: " + path.name)
    return raw.decode("ascii")


def csv_rows(text):
    return list(csv.DictReader(io.StringIO(text)))


def load_plan():
    """Offline startup only. Reject an untrusted denominator before accepting any requests."""
    for module in (freeze, score_memory):
        name = module.__name__.split(".")[-1] + ".py"
        freeze.need(Path(module.__file__).resolve() == RDR / name, "wrong module")
        checked(RDR / name, PINS[name])
    protocol = json.loads(checked(RDR / "protocol.json", PINS["protocol.json"]))
    audit = json.loads(checked(RDR / "audit.json", PINS["audit.json"]))
    freeze.need(protocol["trial"] == audit["trial"] == "E008"
                and protocol["score_authorized"] is False
                and audit["real_score_fields_read"] is False, "source stage")
    # Existing pre-registered reader binds centers, exact keys, kernels, sources,
    # exclusion lock, record sets and windows. No invocation of acquire/audit.
    windows, points, kernels = freeze.contract(create=False)

    def table(name):
        return csv_rows(checked(RDR / name, audit[name + "_sha256_lf"]))

    products = table("products.csv")
    archive = table("archive.csv")
    index = iter(table("key_index.csv"))
    freeze.need(tuple(int(p["orbit"]) for p in products) == ORBIT_IDS, "product order")
    by_orbit = {int(p["orbit"]): p for p in products}
    for orbit, p in by_orbit.items():
        k = kernels[orbit]
        freeze.need(p["frame"] == k["frame"] == protocol["frame"]
                    and p["version"] == k["version"] == "V1.04"
                    and p["software"] == "5.0" and p["released"] == "2014-09-15"
                    and p["product"] == k["product"] and p["url"] == k["url"]
                    and p["spk"] == k["lro_spk"]
                    and int(p["records"]) * 256 == int(p["file_bytes"]), "product binding")
    result = []
    clocks = {}
    for w, row in zip(windows, archive, strict=True):
        orbit = w["orbit"]
        p = by_orbit[orbit]
        start, end = w["first_record"], w["last_record"]
        name = f"{p['product'].lower()}.{start}-{end}.bin"
        freeze.need((row["file"], row["site"], row["product"], row["url"]) ==
                    (name, w["site"], p["product"], p["url"][:-4] + ".dat")
                    and tuple(int(row[k]) for k in ("orbit", "first_record", "last_record",
                              "first_byte", "last_byte", "bytes")) ==
                    (orbit, start, end, w["byte_start"], w["byte_end"], w["nbytes"])
                    and end <= int(p["records"]), "window identity")
        spots = []
        for key in w["point_keys"].split("|"):
            entry = next(index)
            point = points[key]
            o, record, spot = map(int, key.split("/"))
            base = 256 * (record - start)
            lon = base + 40 * spot
            freeze.need((entry["key"], entry["site"], entry["file"], o) ==
                        (key, w["site"], name, orbit) and
                        tuple(int(entry[k]) for k in ("record_in_file_0", "met_offset_0",
                              "lon_offset_0", "lat_offset_0")) == (base//256, base, lon, lon+4)
                        and lon+12 <= w["nbytes"], "key positions")
            met, tick = int(point["met"]), int(point["tick"])
            time = datetime.fromisoformat(point["utc"])
            stamp = met, tick, point["utc"]
            freeze.need(0 <= tick < 2**32 and 0 <= met < 2**31 and
                        datetime.fromisoformat(p["start_utc"]) <= time <=
                        datetime.fromisoformat(p["stop_utc"]) and
                        clocks.setdefault((orbit, record), stamp) == stamp, "clock")
            spots.append(Spot(key, w["site"], base, spot, met, tick,
                              freeze.e7(point["lon_e_deg"]), freeze.e7(point["lat_n_deg"])))
        result.append(Window(name, w["nbytes"], row["sha256"], tuple(spots)))
    freeze.need(next(index, None) is None and len(clocks) == 612, "frame count")
    edges = []
    weights = {}
    for edge in csv_rows(checked(ROOT / "lunokhod_sites/edges.csv", PINS["edges.csv"])):
        a, b = edge["key_a"], edge["key_b"]
        pa, pb = points[a], points[b]
        kind = "same" if pa["record"] == pb["record"] else "cross"
        inv = int(edge["inv_weight"])
        freeze.need(edge["kind"] == kind and inv > 0 and
                    pa["site"] == pb["site"] == edge["site"] and
                    pa["orbit"] == pb["orbit"] == edge["orbit"] and
                    tuple(map(int, a.split("/"))) < tuple(map(int, b.split("/"))), "edge")
        k = kind, int(edge["orbit"])
        weights[k] = weights.get(k, 0) + Fraction(1, inv)
        edges.append(Edge(kind, a, b, inv))
    freeze.need(weights == {(kind, o): Fraction(1, 8) for kind in ("same", "cross")
                            for o in ORBIT_IDS} and len(edges) == len(set(edges)) == 2579
                and sum(e.kind == "same" for e in edges) == 696
                and {k for e in edges if e.kind == "same" for k in (e.a, e.b)} == points.keys(),
                "frozen denominator")
    return Plan(digest(PINS), tuple(result), tuple(edges))
