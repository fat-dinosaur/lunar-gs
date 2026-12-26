"""Share the frozen E014/E008 code only, with E020 inputs and local paths."""
import ast
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
REGION = HERE.with_name("eimmart_region")
REF = HERE.with_name("next_orbit")
ROOT = HERE.parents[1]
CACHE = ROOT / "local/eimmart_orbit"
PIN = "b7c22a4f4682b3cec7603544239b3305ad25b180"
sys.path.insert(0, str(HERE.parent))
from next_orbit.reference import git, check, digest, definitions
from next_orbit.inputs import table

PIDS = ("M1098408548RC", "M1098422839RC")
CENTER = (65.623708,24.1179)
R, FRAME = 1737400, "MOON_ME_DE421"


def frozen(path):
    name = path.relative_to(ROOT).as_posix()
    src = git("show", PIN+":"+name).decode("utf-8-sig")
    check(src == path.read_text(encoding="utf-8-sig"), "file drift "+name)
    return src


p = json.loads(frozen(REF/"plan.json"))
PLAN = dict(trial="E020", orbits=[14225,14227], products=list(PIDS), catalogue=list(CENTER),
            checks=p["checks"], sites=p["sites"], heights_m=p["heights_m"],
            transfer=dict(p["transfer"], strict_upper_bytes=1_000_000_000))


def reuse(file, funcs, **env):
    """Load named function definitions only. No old entry points, import side effects or caches."""
    path = REF / (file+".py")
    src = frozen(path)
    if file == "transfer":
        # Permit the same 1 KiB DAF length probe for a spacecraft SPK.
        check(src.count('ext == "bc" and start') == 2, "length probe guard")
        src = src.replace('ext == "bc" and start', 'ext in ("bc", "bsp") and start')
    tree = ast.parse(src, filename=str(path))
    keys = set(funcs.split())
    tree.body = [a for a in tree.body if isinstance(a, ast.FunctionDef) and a.name in keys]
    check({a.name for a in tree.body} == keys, "wrong function set")
    ns = dict(globals(), **env)
    exec(compile(tree, str(path),"exec"), ns)
    return SimpleNamespace(**{k:ns[k] for k in keys})


def locked():
    def rows(name):
        return list(csv.DictReader(frozen(REGION/(name+".csv")).splitlines()))
    audit = json.loads(frozen(REGION/"audit.json"))
    excl = json.loads(frozen(REGION/"exclusion.json"))
    centers, spots, cams, edges = map(rows, ("centers","spots","cameras","edges"))
    sel = audit["selection"]
    check(sel["site"] == "EIMMARTA" and sel["rank"] == 4 and sel["side"] == "RR"
          and tuple(c["pid"] for c in cams) == PIDS and all(c["flight"] == "-X" for c in cams)
          and [int(c["orbit"]) for c in cams] == PLAN["orbits"]
          and excl["centers_east_north"][-1] == list(CENTER) and excl["legacy_disk_km"][-1] == 76
          and excl["overlaps_previous_orbits"] == excl["overlaps_previous_observations"] == []
          and not audit["authorized_rdr"], "wrong or conflicting identity")
    times = {}
    for v in spots:
        times.setdefault(v["window"],set()).add(v["utc"])
    check(len(centers)==len(times)==364 and len(spots)==3374 and sum(map(len,times.values()))==883
          and len(edges)==13827 and len({v["orbit"] for v in centers})==13, "counts")
    return [dict(site=c["window"], orbit=c["orbit"], utc_first=min(times[c["window"]]),
                 utc_last=max(times[c["window"]]), lon_e_deg=c["lon_e"], lat_n_deg=c["lat_n"])
            for c in centers], cams
