"""Run the prerelease R059 checks or compare in-memory records supplied after disclosure."""
import csv
import io
import json
from fractions import Fraction as F
from math import factorial
from pathlib import Path
import sys

from artificial import exercise
from public_check import surface, digest, read_votes, differences
from regen import development, replay
from review import analyze, require


def bounds():
    # Machin's formula, finite alternating bounds. No floating-point constants in the checks.
    def a(k, n):
        return sum(F((-1)**j, (2*j+1)*k**(2*j+1)) for j in range(n))
    lo, hi = 16*a(5, 54)-4*a(239, 55), 16*a(5, 55)-4*a(239, 54)
    e = sum(F(1, factorial(i)) for i in range(11))
    e_hi = e+F(2, factorial(11))
    require(2*lo*e*63**2 > 256**2, "curvature")
    require(2**103 < e**72 < e_hi**72 < 2**104, "exponential")
    require(72**321*2**234 < factorial(321), "series tail")
    C = F(398942280401432677939946059934381868475858631164934657665925*2**256//10**60, 2**256)
    require(2*hi*C*C < 1 < 2*lo*(C+F(1, 2**190))**2, "normal constant")
    require(F(1, 2**48) < F(1, 4*2**28), "small noise reserve")
    return dict(curvature_below_7_over_8=True, exponential_limits=[103, 104],
                tail_below_two_to_minus_234=True, gaussian_constant_error_below_two_to_minus_190=True)


def prerelease():
    return dict(frozen=surface(), inequalities=bounds(), public_development=development(), artificial=exercise())


def strict_json(data):
    def unique(entries):
        out = {}
        for k, v in entries:
            require(k not in out, "duplicate JSON key")
            out[k] = v
        return out
    def invalid(token):
        raise ValueError("invalid JSON number "+token)
    return json.loads(data, object_pairs_hook=unique, parse_constant=invalid)


def compare_disclosed(*, requests, groups, summary, receipt, seed, inputs, predictions):
    """Raw public bytes only, seed as 32 bytes. No automatic lookup or private directory."""
    reference, pred = strict_json(receipt), strict_json(predictions)
    supplied = {"requests.csv": requests, "groups.csv": groups, "summary.json": summary}
    require({k: digest(v) for k, v in supplied.items()} == reference["files"], "unbound score tables")
    require(digest(inputs) == reference["input"] and digest(predictions) == reference["prediction"],
            "score inputs")
    params = strict_json(inputs)
    require(pred["schema"] == "E018.prediction.1" and pred["dev"] is False
            and pred["job_sha256"] == params["job"] and pred["image_sha256"] == params["image"],
            "prediction identity")
    entries = pred["predictions"]
    require(set(entries) == {f"{i:04d}" for i in range(1, 9217)}
            and all(len(h) == 64 and h == bytes.fromhex(h).hex() for h in entries.values()), "ledger keys")
    text = requests.decode("ascii")
    observed, votes, checks = analyze(io.StringIO(text), 64, formal=True)
    table = {r["key"]: r for r in csv.DictReader(io.StringIO(text))}
    seen = {}

    def visit(key, g, c, m, payload, chord):
        row = table[key]
        require([int(row[k]) for k in ("group", "case", "m")] == [g, c, m], "anonymous mapping "+key)
        require((float(row["chord_lo"]), float(row["chord_hi"])) == chord, "chord "+key)
        fields = tuple(v for k, v in row.items() if k not in ("key", "group", "case", "m", "level", "eps", "d"))
        item = entries[key], fields
        require(seen.setdefault(payload, item) == item, "duplicate observations disagree "+key)

    recomputed = replay(seed, 64, False, visit)
    require(recomputed["input_sha256"] == digest(inputs) and recomputed["input"] == params, "regenerated input")
    require(len(seen) == recomputed["distinct_observations"], "payload count")
    return dict(replayed=recomputed, guards=checks, votes=observed["votes"], passed=observed["passed"],
                groups=differences(votes, read_votes(io.StringIO(groups.decode("ascii")))),
                summary=differences(observed, strict_json(summary)),
                prediction_seal_reproduced_from_full_records=False)


if __name__ == "__main__":
    target = Path(__file__).with_name("development.json")
    result = json.dumps(prerelease(), sort_keys=True, indent=2, allow_nan=False)+"\n"
    if sys.argv[1:] == ["--record"]:
        with target.open("x", encoding="utf-8", newline="\n") as out:
            out.write(result)
    else:
        require(not sys.argv[1:] and result == target.read_text(encoding="utf-8"), "development replay changed")
    print("R059 developer and synthetic checks only: OK")
