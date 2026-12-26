"""R038 离线读取。仅限指定 Git 提交中的公开元数据与本目录的复算表。"""
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
MAIN = "56a8de00879125350f34d286b88f5d1770ceae0c"
PLAN = "3f163ffe2484e6ceb4efbcf79497b0bfbfa31caf"
BASE = "4b107f1b126a7e837ac43f924e7c965646a50390"
GEOM = "4d0dadbdf5dc45fcfbf87e7713f20e7bcdaffc65"
OLD = "e7916ca309ab60660ca1751d0feb5e071bf9251e"
DATA = "04_月球数据/"
NEXT = DATA+"next_region/"
NAMES = ("discovery", "queue", "cameras", "tracks", "centers", "spots", "edges", "requests")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def git(*args, stdin=None):
    return subprocess.check_output(["git", "--no-replace-objects", "-c", "core.quotepath=false", *args],
                                   cwd=HERE.parents[2], input=stdin)


def grab(keys):
    stream = io.BytesIO(git("cat-file", "--batch", stdin="".join(k+"\n" for k in keys).encode()))
    result = {}
    for key in keys:
        info = stream.readline().split()
        require(len(info) == 3 and info[1] == b"blob", "缺失或不是文件 "+key)
        raw = stream.read(int(info[2]))
        require(stream.read(1) == b"\n", "Git 对象结束符")
        result[key] = raw
    require(not stream.read(1), "对象计数")
    return result


def read_csv(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def printed(items):
    f = io.StringIO()
    out = csv.DictWriter(f, fieldnames=list(items[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(items)
    return f.getvalue().encode()


def digest(raw):
    return sha256(raw).hexdigest()


def join(values):
    return "|".join(map(str, sorted(values)))


def load():
    for child, parent in ((GEOM, PLAN), (PLAN, BASE)):
        require(git("rev-list", "--parents", "-n", "1", child).decode().split() == [child, parent],
                "父提交")
    require(git("merge-base", MAIN, GEOM).decode().strip() == BASE, "共同祖先")
    require(set(git("diff", "--name-only", BASE, PLAN).decode().splitlines()) ==
            {NEXT+"plan.md", NEXT+"exclusion.json"}, "预登记边界")
    paths = [GEOM+":"+NEXT+name+".csv" for name in NAMES] + [GEOM+":"+NEXT+"audit.json"]
    paths += [rev+":"+NEXT+name for rev in (PLAN, GEOM) for name in ("plan.md", "exclusion.json")]
    paths += [OLD+":"+DATA+"new_region/"+name for name in ("plan.md", "sources.csv", "regions.json")]
    paths += [BASE+":"+DATA+"reiner_sites/plan.md"]
    data = grab(paths)
    require(all(data[PLAN+":"+NEXT+name] == data[GEOM+":"+NEXT+name]
                for name in ("plan.md", "exclusion.json")), "约定事后改变")
    files = {k: read_csv(data[GEOM+":"+NEXT+k+".csv"]) for k in NAMES}
    files["lock"] = json.loads(data[PLAN+":"+NEXT+"exclusion.json"])
    files["public"] = json.loads(data[GEOM+":"+NEXT+"audit.json"])
    files["old_sources"] = read_csv(data[OLD+":"+DATA+"new_region/sources.csv"])
    files["regions"] = json.loads(data[OLD+":"+DATA+"new_region/regions.json"])["sites"]
    files["pins"] = {k: digest(v) for k, v in data.items()}
    return files
