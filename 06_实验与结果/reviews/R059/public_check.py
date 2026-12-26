"""Read only the locked public files. No imports of scoring, custody or generation entry points."""
import ast
import csv
from hashlib import sha256
from pathlib import Path
import importlib.util
import json
import math
from review import require, VOTES
from chord_review import check_examples

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
R = ROOT/"06_实验与结果/replication/E018"
PIN = "c84a44a295d7c43fbdaa7cd751112433f17291e856a91a5f3af41487c2f5ff87"


def digest(blob):
    return sha256(blob).hexdigest()


def locks():
    frozen = (R/"freeze.json").read_bytes()
    commitment = json.loads((R/"commitment.json").read_bytes())
    require(PIN == commitment["freeze"] == digest(frozen) and commitment["groups"] == 64,
            "freeze or denominator")
    expected = json.loads(frozen)["sources"]
    require(len(expected) == 18, "source count")
    for key, target in expected.items():
        require(not Path(key).is_absolute() and not {"..", "local"}.intersection(Path(key).parts),
                "unexpected path")
        require(digest((ROOT/key).read_bytes()) == target, "source mismatch "+key)
    return expected


def surface():
    expected = locks()
    # Read AST for the dispatcher. Execute the locked public chord baseline only.
    tree = ast.parse((R/"predict18.py").read_bytes())
    fn, = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "predict"]
    names = [a.arg for a in fn.args.args]
    require(names == ["y", "z", "eps"], "dispatcher signature")
    module = importlib.util.spec_from_file_location("r059_locked_chord", R/"chord18.py")
    helper = importlib.util.module_from_spec(module)
    module.loader.exec_module(helper)
    return dict(frozen_sources=len(expected), freeze_sha256=PIN, prediction_arguments=names,
                chord=check_examples(helper.interval))


def differences(reference, candidate, path="", *, limit=30):
    """Report differing leaves with the two values. No tolerance on decisions or counts."""
    failures, compared = [], 0
    def visit(left, right, label):
        nonlocal compared
        if isinstance(left, dict) and isinstance(right, dict):
            for key in sorted(set(left) | set(right)):
                visit(left.get(key, "<missing>"), right.get(key, "<missing>"), label+"/"+key)
            return
        if isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
            for i, pair in enumerate(zip(left, right, strict=True)):
                visit(*pair, label+"/"+str(i))
            return
        compared += 1
        if type(left) != type(right) or left != right:
            failures.append(dict(path=label, expected=left, observed=right))
    visit(reference, candidate, path)
    return dict(leaves=compared, differences=len(failures), first=failures[:limit])


def read_votes(stream):
    reader = csv.DictReader(stream, strict=True)
    require(tuple(reader.fieldnames) == VOTES, "group fields")
    rows = []
    for fields in reader:
        require(set(fields) == set(VOTES), "group columns")
        nums = {key: (int(s) if key in VOTES[:5] else float(s)) for key, s in fields.items()}
        require(all(math.isfinite(x) for x in nums.values()), "vote values")
        rows.append(nums)
    return rows


if __name__ == "__main__":
    print(json.dumps(surface(), sort_keys=True, indent=2))
