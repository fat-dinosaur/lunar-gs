"""Post-freeze R208 audit. No writing, no author CLI flags."""
import json
import runpy
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent/"R208"
own = runpy.run_path(str(HERE/"verify.py"))
D, S, box, require, hull, project, pieces, commutator = (
    own[n] for n in ("D","S","box","require","hull","project","pieces","commutator")
)


def pinned():
    expected = {
        "area.py": "0b25e591229c934107e37a40df2c2dd680be0d3112f91e7bc8046a8d9e894be4",
        "area.json": "f5591039dc6ea77d777512d0db3c5574864d5c477de355839c875769badad891",
    }
    for name, digest in expected.items():
        data = (SOURCE/name).read_bytes().replace(b"\r\n", b"\n")
        require(sha256(data).hexdigest() == digest, name)
    lib = runpy.run_path(str(SOURCE/"area.py"))
    stored = json.loads((SOURCE/"area.json").read_text("ascii"))
    require(lib["proof"]() == stored, "archive changed")
    return lib, stored


def encloses(bounds, x):
    return F(bounds[0])*S <= x.lo and x.hi <= F(bounds[1])*S


def verify_endpoints(c, other, original):
    """Centre at each subinterval's midpoint. New test of the published enclosures."""
    count, deepest = 0, 0
    stack = [(own["TRANSVERSE"], 0)]
    while stack:
        y, depth = stack.pop()
        dy = y-y.centre()
        mid = own["endpoints"](c, y.centre(), other)
        valid = True
        for j, side in enumerate(("left", "right")):
            _, tangent = project((box(c), y), j, other, (box(0),box(1)))
            valid &= encloses(original[side], mid[j]+tangent[0]*dy)
        if valid and encloses(original["gap"], commutator(c, y, other)):
            count += 1
            deepest = max(depth, deepest)
        else:
            require(depth < 14, ("unresolved", c, y))
            stack.extend((p, depth+1) for p in pieces(y, 2))
    return {"verified_pieces":count, "max_depth":deepest}


def check():
    lib, frozen = pinned()
    ours = own["check"]()
    require(ours == json.loads((HERE/"independent.json").read_text("ascii")), "dyadic result")
    for name, field in (("view","v"),("sun","s")):
        for ends, x in zip(frozen[name], own[field][2], strict=True):
            require(encloses(ends, x), (name, ends, x))
    require(encloses(frozen["skew"], own["slope"]), "line direction")
    require(frozen["source"] == ours["vector_sha256"], "different inputs")
    scale = frozen["integer_scale"]
    require(scale == 10**15, "wrong scale")
    audit = []
    for entry, original, result in zip(own["CASES"], frozen["cases"], ours["bands"], strict=True):
        c, other, _ = entry
        require(entry == (original["center"],original["alternative"],original["alpha"]), "case")
        row = dict(c=c, **verify_endpoints(c, other, original))
        if other == -1:
            try:
                lib["order"](c, other, 128)
            except ArithmeticError as error:
                label, location, bracket = error.args[0]
                require(label == "commutator" and location == c and F(bracket[0]) < 0 < F(bracket[1]),
                        "unexpected coarse-grid result")
                row["original_128_inconclusive"] = bracket
            else:
                raise ArithmeticError("expected an unresolved coarse test")
        # The independent rectangles are at least as wide in each half as the
        # author's overcover, and certify all of the author's published slacks.
        full = own["endpoints"](c, own["TRANSVERSE"], other)
        require(full[0].lo <= F(original["left"][0])*S and
                full[1].hi >= F(original["right"][1])*S, "wrong overcover")
        for j, (half, slack) in enumerate(zip(result["halves"], original["strict_slack"], strict=True)):
            require(half["old"] == j+1 and (F(half["ratio_lower"])-1)*scale > slack > 0,
                    "slack not confirmed")
        row["both_margins_enclosed"] = True
        audit.append(row)
    return audit


if __name__ == "__main__":
    print(json.dumps(check(), indent=2, sort_keys=True))
