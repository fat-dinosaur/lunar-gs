"""Check official per-ray visibility traces and issue the fixed decisions."""
from collections import Counter
import csv
import hashlib
import json
import numpy as np

from grid import BINS, QS, out, save


def read(path):
    with path.open(encoding="utf8") as f:
        return [{k: v if k == "key" else float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def visibility(q, cpu, gpu):
    # Replay sorted tile lists using the actual stored projected means and conics.
    # This is checked against both the last-contributor ordinal and transmittance.
    ids = cpu["o_ids"]
    xy = (np.arange(q)+4*q)
    x, y = np.meshgrid(xy, xy)
    tile = ((9*q+15)//16*(y//16)+x//16).ravel()
    pts = np.column_stack((x.ravel(), y.ravel()))
    spans, sequence = gpu["spans"], gpu["seq"]
    mu, con = gpu["mu"].astype(float), gpu["con"].astype(float)
    nbad, nlast, near, terr, ties = 0, 0, 0, 0., 0
    for t in np.unique(tile):
        loc = np.where(tile == t)[0]
        first, end = spans[t]
        index = sequence[first:end]
        dep = gpu["depth"][index]
        x, y = (pts[loc, None, :]-mu[index]).transpose(2, 0, 1)
        a, b, c, op = con[index].T
        power = -.5*(a*x*x+c*y*y)-b*x*y
        alpha = op*np.exp(power)
        mask = (power <= 0.) & (alpha >= np.float32(1./255.))
        near += int((abs(alpha-np.float32(1./255.)) < 1.e-8).sum())
        active = np.where(mask, alpha, 0.)
        ordinals = np.arange(1, len(index)+1)
        last = np.max(mask*ordinals, axis=1)
        nlast += int((last != gpu["last"][loc]).sum())
        trans = np.prod(1.-active, axis=1)
        terr = max(terr, float(np.max(abs(trans-gpu["T"][loc]))))
        used = np.where(mask.any(axis=0))[0]
        ties += int((np.diff(dep[used]) <= 0).sum())
        pos, k = np.nonzero(mask)
        expected = ids[loc]
        if mask.sum(axis=1).max() > ids.shape[1]:
            nbad += sum(not np.array_equal(row[row >= 0], index[ok])
                        for row, ok in zip(expected, mask, strict=True))
        else:
            replay = np.full_like(expected, -1)
            replay[pos, (np.cumsum(mask, axis=1)-1)[pos, k]] = index[k]
            nbad += int(np.any(replay != expected, axis=1).sum())
    return dict(visibility=nbad, last_mismatch=nlast, near_gate=near, T_replay=terr, tied=ties)


def decide(path, row, official, fds):
    key, q = row["key"], int(row["q"])
    with np.load(path/"cpu_rays"/(key+".npz")) as c, np.load(path/"gpu_rays"/(key+".npz")) as g:
        replay = visibility(q, c, g)
        ref = np.array([c["red"], c["o_A"], c["tag"]])
        per = np.max(abs(g["image"]-ref), axis=1)
        radius = int(np.sum(c["radius"] != g["radii"]))
        cross_t = float(np.max(abs(c["o_T"]-g["T"])))
    numerical = max(max(r["err_o"], r["err_u"]) for r in fds[-2:])
    backend = abs(row["Do"]-official["slope"])
    e = max(numerical, backend)
    tau = max(5*e, abs(row["Dp"])*.1)
    flags = {
        "event": any(r["events"] for r in fds[-2:]),
        "unsafe": any(r["invalid"] for r in fds[-2:]),
        "signals": max(*per, cross_t, replay["T_replay"]) > 2e-5,
        "support": any(replay[k] for k in ("visibility", "tied", "last_mismatch")),
        "official": backend > 2e-5,
        "precision": numerical > 1e-6,
    }
    good = not any(flags.values())
    pos, neg = row["Do"] > tau, row["Du"] < -tau
    return dict(key=key, n=int(row["n"]), q=q, ix=int(row["ix"]), iy=int(row["iy"]),
                Do=row["Do"], Du=row["Du"], Dp=row["Dp"], cuda=official["slope"],
                max_red=per[0], max_A=per[1], max_tag=per[2], max_T=cross_t, radius=radius,
                **replay, e_fd=numerical, e_gpu=backend, error=e, tau=tau,
                reasons=" ".join(k for k in flags if flags[k]),
                valid=int(good), positive=int(pos), plain_negative=int(neg), passed=int(good and pos and neg))


def main(path):
    cpu = read(path/"cpu.csv")
    gpu = read(path/"gpu.csv")
    steps = read(path/"steps.csv")
    cells = []
    for j, (a, b) in enumerate(zip(cpu, gpu, strict=True)):
        detail = steps[j*7:(j+1)*7]
        if a["key"] != b["key"] or any(r["key"] != a["key"] for r in detail):
            raise ValueError("Misaligned rows")
        cells.append(decide(path, a, b, detail))
    save(path/"cells.csv", cells)
    summary = []
    for n in BINS:
        for q in QS:
            rows = [r for r in cells if r["n"] == n and r["q"] == q]
            if len(rows) != 16:
                raise ValueError("Missing phases")
            count = lambda key: sum(r[key] for r in rows)
            item = dict(n=n, q=q, valid=count("valid"), passes=count("passed"),
                        positive_valid=sum(r["positive"]*r["valid"] for r in rows),
                        neg_u_valid=sum(r["plain_negative"]*r["valid"] for r in rows),
                        mean_Do=np.mean([r["Do"] for r in rows]), mean_Du=np.mean([r["Du"] for r in rows]),
                        rejected=dict(Counter(k for r in rows for k in r["reasons"].split())))
            summary.append(item)
            print(item)
    passed = []
    for a in range(4):
        for b in range(4):
            primary = [r for r in cells if (r["ix"], r["iy"]) == (a, b) and r["n"] >= 8 and r["q"] >= 16]
            if len(primary) != 4:
                raise ValueError("Missing primary cells")
            if all(r["passed"] for r in primary):
                passed.append([a, b])
    middle = sum(j == 0 for _, j in passed)
    report = dict(summary=summary, passing_phases=passed, middle=middle, stable=len(passed) >= 12 and middle >= 3,
                  sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(path.glob("*.csv"))})
    with (path/"report.json").open("x", encoding="utf8", newline="\n") as f:
        json.dump(report, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main(out())
