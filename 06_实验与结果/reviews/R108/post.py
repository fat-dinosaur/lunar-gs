"""R108. Verify and tally public simulated receipts without importing prediction or scoring."""
import csv
import hmac
import io
import json
from math import comb, fsum
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rebuild import PINS, PUBLIC, ROOT, checkpath, digest, need, setup

if __name__ == "__main__":
    need(len(sys.argv) == 2, "post.py TAG")
    setup(sys.argv[1])

import numpy as np
import audit
sys.path.insert(0, str(ROOT/"04_月球数据"))
from relief_fission.private import generate  # published deterministic simulation only

METHODS = audit.FIXED + audit.UPDATED
PROTECTED = ("guard", "tent", "calibrated", "control")
FAMILIES = ("smooth", "crater", "rim", "rough")
REGIMES = ("nominal", "middle", "stress")
IDS = tuple(f"{i:04d}" for i in range(768))
PIX = 65**2
CHAIN = tuple(PINS)[1:]


def canonical(obj):
    return (json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))+"\n").encode()


def parse(raw):
    obj = json.loads(raw)
    need(canonical(obj) == raw, "noncanonical payload")
    return obj


def pretty(obj):
    return (json.dumps(obj, sort_keys=True, allow_nan=False, indent=2)+"\n").encode()


def table(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode()


def record(path, data, save):
    if save and not path.exists():
        with path.open("xb") as f:
            f.write(data)
    need(path.read_bytes() == data, "evidence differs "+path.name)


def ledger(folder):
    pub = {}
    for key in PINS:
        raw = (PUBLIC/(key+".json")).read_bytes()
        need(digest(raw) == PINS[key], key)
        if key in CHAIN:
            need(checkpath(folder/(key+".json")).read_bytes() == raw, key)
        pub[key] = parse(raw)
        need(pub[key]["id"] == "E025", key)
    freeze = pub["freeze"]
    need((freeze["groups"], freeze["cases"], tuple(freeze["methods"])) == (64, 768, METHODS), "freeze")
    for rel, pin in freeze["source"].items():
        need(digest((ROOT/rel).read_bytes()) == pin, rel)
    master = bytes.fromhex(pub["reveal"]["master"])
    need(len(master) == 32 and master != bytes(range(32)), "split")
    need(pub["commitment"] == dict(id="E025", development=False, freeze=PINS["freeze"],
                                   master=digest(b"E025/seed/v1\0"+master)), "commitment")
    for child, parent in zip(CHAIN[1:], CHAIN):
        need(pub[child][parent] == PINS[parent], child)
    inp, out = (pub[key]["files"] for key in ("input", "prediction"))
    for sub, listing in (("in", inp), ("out", out)):
        need(tuple(listing) == IDS, sub)
        root = checkpath(checkpath(folder/"work")/sub)
        need({f.name for f in root.iterdir()} == {k+".bin" for k in IDS}, sub)
    need(list(inp.values()) == sorted(set(inp.values())), "anonymous order")
    return master, inp, out


def pair_index(master):
    # A white injection is identical across the three regimes. Its digest needs no group labels.
    lookup = {}
    for g in range(64):
        batch = generate(master, g)
        by_name = {(t["family"], t["regime"]): t for t in batch}
        need(len(batch) == len(by_name) == 8, "pairs")
        for family in FAMILIES:
            a, b = (by_name[family, r] for r in ("nominal", "stress"))
            for key in ("zeta", "x"):
                need(a[key].tobytes() == b[key].tobytes(), "unpaired "+key)
            sig = digest(a["zeta"].tobytes())
            need(sig not in lookup, "nonunique injection")
            lookup[sig] = g, family, a, b
    return lookup


def white(master, g, family, key):
    spec = b"E025/relief_fission/v1/"+g.to_bytes(8, "big")+f"/{family}/{key}".encode()
    number = int.from_bytes(hmac.digest(master, spec, "sha256"), "big")
    return np.random.Generator(np.random.PCG64(number))


def world(master, lookup, y, zeta, mix):
    g, family, a, b = lookup[digest(zeta.tobytes())]
    need(zeta.tobytes() == a["zeta"].tobytes(), "injection")
    if y.tobytes() == a["y"].tobytes():
        r = "nominal"
    elif y.tobytes() == b["y"].tobytes():
        r = "stress"
    else:
        r = "middle"
    xi = white(master, g, family, "xi").standard_normal(y.shape)
    need(np.array_equal(zeta, white(master, g, family, "zeta").standard_normal(y.shape)), "zeta")
    rng = white(master, g, family, "plane")
    base = rng.uniform(-5., 5.)
    east, south = rng.uniform(-.1, .1, 2)
    axis = (np.arange(65)-32)*1.5
    x = a["x"]
    noise = (audit.nominal(xi), audit.nominal(xi)@mix, audit.pressure(xi))[REGIMES.index(r)]
    error = float(np.max(np.abs(y-(x+base+east*axis+south*axis[:, None]+noise))))
    need(error < audit.MAP_ATOL, "wrong regime or perturbation")
    return g, family, r, x, error


def read_file(folder, sub, idx, signature):
    payload = checkpath(folder/"work"/sub/(idx+".bin")).read_bytes()
    need(digest(payload) == signature, idx+" "+sub+" digest")
    return payload


def decode(payload):
    pos = len(METHODS)*PIX*8
    images = np.frombuffer(payload[:pos], "<f8").reshape(len(METHODS), 65, 65)
    doc = parse(payload[pos:])
    need(set(doc) == {"notes", "region"}, "fields")
    need(type(doc["region"]) is list and len(doc["region"]) == 2
         and all(type(x) in (int, float) and 0 <= x <= 1 for x in doc["region"]), "region")
    return dict(zip(METHODS, images, strict=True)), doc["notes"], tuple(doc["region"])


def measures(outputs, notes, truth):
    maps = np.stack([outputs[k] for k in METHODS])
    loss = audit.losses(maps-truth)
    gains = loss[METHODS.index("plane")]-loss
    t = audit.project(truth).ravel()
    coef = (audit.project(maps).reshape(len(maps), -1)@t)/(t@t)
    need(np.isfinite(loss).all() and np.isfinite(coef).all(), "nonfinite score")
    results = {}
    for j, name in enumerate(METHODS):
        rec = notes.get(name)
        d = gains[j]
        ok = bool(np.all((d > 1e-8) & (d >= loss[METHODS.index("plane")]*.01)))
        row = dict(loss=loss[j].tolist(), gain=d.tolist(), coef=float(coef[j]),
                   good=ok, worse=bool(np.any(d < -1e-10)))
        if rec is not None:
            diff = np.array(rec["lb"])-d
            row.update(act=any(rec["weights"]), gap=bool(np.any(diff > 1e-10)),
                       excess=diff.tolist(), **rec)
        results[name] = row
    return results


def verify_all(folder):
    master, inp, out = ledger(folder)
    lookup = pair_index(master)
    # Positive square root in spatial coordinates. No FFT or original middle-regime routine.
    K = audit._K
    eig, U = np.linalg.eigh(.5*(np.eye(65)+(2.25*330/201670)*(K@K)))
    mix = (U*np.sqrt(eig))@U.T
    results, failed, verified = [], [], set()
    for index, idx in enumerate(IDS):
        try:
            src = read_file(folder, "in", idx, inp[idx])
            y, zeta = np.frombuffer(src, "<f8").reshape(2, 65, 65)
            maps, notes, region = decode(read_file(folder, "out", idx, out[idx]))
            need(audit.verify(y, zeta, maps, notes) is True, "checker")
            trace = audit.inspect(y, zeta, maps, notes)
            need(region == trace["window"], f"region {region} vs {trace['window']}")
            g, family, r, x, err = world(master, lookup, y, zeta, mix)
            key = g, family, r
            need(key not in verified, "duplicate key")
            verified.add(key)
            results.append(dict(idx=idx, group=g, family=family, regime=r, region=region,
                                covered=region[0] <= REGIMES.index(r)/2 <= region[1],
                                error=err, trace=trace, methods=measures(maps, notes, x)))
        except Exception as exc:
            failed.append(dict(idx=idx, reason=type(exc).__name__+" "+str(exc)))
            print("FAIL", failed[-1], flush=True)
        if (index+1) % 96 == 0:
            print("checked", index+1, "failed", len(failed), flush=True)
    if failed:
        record(folder/"first_failures.json", pretty(failed), True)
        raise ValueError("original failures recorded; no tally")
    need(verified == {(g, f, r) for g in range(64) for f in FAMILIES for r in REGIMES}, "coverage")
    return results


def cp_upper(k, n):
    """Invert binomial P(X<=k)=0.05 via bisection."""
    lo, hi = 0., 1.
    for _ in range(64):
        mid = (lo+hi)*.5
        cdf = fsum(comb(n, j)*mid**j*(1-mid)**(n-j) for j in range(k+1))
        if cdf < .05:
            hi = mid
        else:
            lo = mid
    return hi


def ballots(results):
    votes = []
    for g in range(64):
        group = [x for x in results if x["group"] == g]
        stress = [x for x in group if x["regime"] == "stress"]
        hard = [x for x in group if x["regime"] != "nominal" and x["family"] != "smooth"]
        need((len(group), len(stress), len(hard)) == (12, 4, 6), "denominator")

        def good(batch, method):
            return sum(x["methods"][method]["good"] for x in batch)

        safe = [x["methods"][name] for x in stress for name in PROTECTED]
        nc, nt = good(hard, "calibrated"), good(hard, "control")
        sc, sg = good(stress, "calibrated"), good(stress, "guard")
        sflat = good([x for x in stress if x["family"] == "smooth"], "calibrated")
        votes.append(dict(group=g, failures=sum(m["worse"] or m["gap"] for m in safe),
                          active=sum(m["act"] for m in safe), hard_cal=nc, hard_control=nt,
                          stress_cal=sc, stress_guard=sg, stress_cal_flat=sflat,
                          h1_bad=int(any(m["worse"] or m["gap"] for m in safe)),
                          h2=int(nc >= 2), h3=int(nc >= 2)-int(nt >= 2),
                          h4=int(sc > 0)-int(sg > 0), only_flat=int(sc == sflat == 1 and sg == 0)))

    def count(k):
        return sum(x[k] for x in votes)

    def paired(k):
        a = [x[k] for x in votes]
        return dict(net=sum(a), wins=a.count(1), losses=a.count(-1), passed=sum(a) >= 8)

    p = cp_upper(count("h1_bad"), 64)
    answer = dict(H1=dict(fail=count("h1_bad"), upper=p, passed=p <= .05,
                          activated=count("active"), groups_active=sum(bool(x["active"]) for x in votes)),
                  H2=dict(calibrated=count("h2"), passed=count("h2") >= 32),
                  H3=dict(control=sum(x["hard_control"] >= 2 for x in votes), **paired("h3")),
                  H4=dict(calibrated=sum(x["stress_cal"] > 0 for x in votes),
                          guard=sum(x["stress_guard"] > 0 for x in votes), only_flat=count("only_flat"),
                          **paired("h4")))
    return votes, answer


def main():
    folder = setup(sys.argv[1])
    rows = verify_all(folder)
    votes, verdict = ballots(rows)
    record(folder/"independent.json", canonical(rows), True)
    record(folder/"ballots.csv", table(votes), True)
    record(folder/"verdict.json", pretty(verdict), True)
    print(pretty(verdict).decode())


if __name__ == "__main__":
    main()
