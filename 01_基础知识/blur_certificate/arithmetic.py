"""Reproduce R032 and check AB02 against the original publication without overwriting it."""
from copy import deepcopy
from fractions import Fraction as Q
import argparse
import hashlib
import json
from pathlib import Path
import sys
import warnings

from certificate import decide, exclude, headroom, verify
from optical import num, Histogram

ROOT = Path(__file__).resolve().parent


def old_score(report, b):
    # The former num accepted Q and returned Q(x). Reproduce only its arithmetic.
    b, a = Q(b), Q(0)
    def gain(z):
        return 2*(b-a)*Q(z)+a*a-b*b
    bounds = sorted((gain(report["bands"][0][0]), gain(report["bands"][-1][1])))
    witnesses = list(map(gain, report["witness_heights"]))
    return dict(status="improves" if witnesses and bounds[0] > 0 else "not_positive",
                gain_outer=list(map(str, bounds)), witness_gains=list(map(str, witnesses)))


def rejects(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError("unexpectedly accepted a non-native scalar")


def exercise(packet, reference):
    # NumPy is only required to exhibit the fixed-width failure, never for the verifier.
    import numpy as np
    p, q = 5621900002, 3307000001
    poison = Q(np.int64(p), np.int64(q))
    good = Q(p, q)
    assert type(poison.numerator) is np.int64 and str(poison) == str(good)
    report = verify(**packet)
    assert report == reference["verified"]
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter("always")
        legacy = old_score(report, poison)
    assert messages and legacy["status"] == "improves"
    clean = decide(report, 0, str(good))
    assert clean == decide(report, 0, good) and clean["status"] == "can_harm"
    zs = list(map(Q, report["witness_heights"]))
    assert list(map(Q, clean["witness_gains"])) == [z*z-(z-good)**2 for z in zs]
    assert max(map(Q, clean["witness_gains"])) < 0 and min(map(Q, legacy["witness_gains"])) > 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for x in (poison, np.int64(1), Q(np.int32(1), np.int32(2)), True, 0.5):
            rejects(num, x)
            rejects(decide, report, x, 0)
            rejects(decide, report, 0, x)
        bad = dict(packet["spec"], H=poison)
        rejects(exclude, bad, packet["data"])
        rejects(Histogram, [0, 1], [poison])
        bad = deepcopy(packet["data"])
        bad[0][0] = poison
        rejects(exclude, packet["spec"], bad)
        bad = deepcopy(packet["witnesses"][:1])
        bad[0]["parts"][0][0] = poison
        rejects(verify, packet["spec"], packet["data"], [], bad)
        bad = deepcopy(packet["exclusions"][:1])
        bad[0]["test"][2] = np.int64(bad[0]["test"][2])
        rejects(verify, packet["spec"], packet["data"], bad)
        rejects(headroom, *[packet[k] for k in ("spec", "data", "exclusions", "witnesses")], 0, poison)
        replay = dict(packet, exclusions=iter(packet["exclusions"]))
        assert headroom(**replay, initial=0, updated="1/2") == reference["short_margin"]
        big = Q(10**150+1, 10**150-1)
        assert decide(report, 0, big) == decide(report, 0, str(big))
    return dict(python=sys.version.split()[0], numpy=np.__version__, candidate=str(good),
                old=legacy, warning_categories=sorted({str(m.message) for m in messages}),
                exact=clean, rejected_fixed_width=True, generator_headroom=reference["short_margin"])


def digest(name):
    return hashlib.sha256((ROOT/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def rerun():
    import run
    original = json.loads((ROOT/"evidence.json").read_text(encoding="utf-8"))
    saved = json.loads((ROOT/"proof.json").read_text(encoding="utf-8"))
    result = exercise(saved, original)
    values, proof = run.compute()
    assert proof == saved
    old, new = original.pop("sha256_lf"), values.pop("sha256_lf")
    assert values == original and old.keys() == new.keys()
    changed = {k: dict(old=old[k], new=new[k]) for k in old if old[k] != new[k]}
    assert set(changed) == {"optical.py", "certificate.py", "gate.py"}
    return dict(scalar=result, historical="4a9c137", unchanged_payload=sorted(values),
                updated_sources=changed,
                sha256_lf={k: digest(k) for k in ("proof.json", "evidence.json", "arithmetic.py")})


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without -O")
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    content = json.dumps(rerun(), sort_keys=True, indent=2, allow_nan=False)+"\n"
    audit = ROOT/"arithmetic.json"
    if args.save:
        audit.write_text(content, encoding="utf-8", newline="\n")
    assert audit.read_text(encoding="utf-8") == content
    print("Reproduced arithmetic audit and all original legal results.")
