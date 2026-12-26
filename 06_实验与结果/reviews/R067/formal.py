"""Formal E021 proof pass. Use the original R067 audit, never the predictor."""
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from formal_input import REV, TOTAL, NAMES, check_code, encode, finish, need, pretty, rows

check_code()
import a_check as A
import b_check as B
from review import scalar


def audit(path):
    details = {}
    totals, states, ap, bp = (Counter() for _ in range(4))
    trace, interval_trace = sha256(), sha256()
    worst, packet = {}, {}
    for ident, truth, wire, pin, v in rows(path, details):
        group, base, arm, m, level, shift, eps, gain, _, y, z = truth
        case = 3*base+arm
        d = F(shift)
        cert = v["dual"]
        row_key = [ident, group, case, m]
        if int(ident) % 864 == 0:
            print("checking", ident, flush=True)

        def observe(j, cut, sums, gaps, den):
            k, ts, col = cut["kind"], cut["ticks"], cut["column"]
            need(not ts[0] <= d*B.D <= ts[-1], ("truth in closed cut", j))
            bp[k+"_columns"] += 1
            bp[k+"_segments"] += len(gaps)
            bp["entries"] += len(col)
            bp["ticks"] += len(ts)
            bp["max_mass"] = max(bp["max_mass"], sum(map(abs, col)))
            bp["max_node_sum"] = max(bp["max_node_sum"], max(sums))
            bp["unit_segments"] += sum(b == a+1 for a, b in zip(ts, ts[1:]))
            margin = F(min(gaps), den)
            if k not in worst or margin < worst[k]:
                i = gaps.index(min(gaps))
                data = dict(id=row_key, y=y, z=z, eps=eps, cert=cert)
                worst[k] = margin
                packet[k] = (data, cut, i, sums[i:i+2], margin)
            trace.update(encode([row_key, j, k, ts, sums, gaps, den]))

        try:
            proof = B.check_record(y, z, eps, wire, pin, observe=observe)
            states[proof["status"]] += 1
            lo, hi = proof["gain"]
            need(lo <= F(gain, 1024) <= hi, "gain containment")
            totals["gain_narrowed"] += int(hi-lo < F(1, 2))
            triple = [v[k] for k in NAMES[:3]]
            counts = A.audit(y, z, eps, triple)
            for name, (whole, part) in counts.items():
                ap[name+"_cells"] += whole
                ap[name+"_subcells"] += part
            boxes = [*triple, cert["inflated"], cert["interval"], v["joint"]]
            for name, pair in zip(NAMES, boxes, strict=True):
                l, h = map(F, pair)
                need(-F(1, 2) <= l <= d <= h <= F(1, 2), ("interval", name))
                step = max(l, min(h, 0))
                need(0 <= step/d <= 1, ("step", name))
                need(level != "flat" or h-l == 1, ("flat", name))
                totals[name+"_directions"] += int(step != 0)
                totals["intervals"] += 1
            interval_trace.update(encode([row_key, boxes, cert["status"], cert["gain"], counts]))
            totals["flat"] += int(level == "flat")
            totals["rows"] += 1
        except Exception as exc:
            raise ValueError(("failed proof", row_key, str(exc))) from exc
    need(totals["rows"] == TOTAL and totals["flat"] == TOTAL//6 and
         totals["intervals"] == TOTAL*len(NAMES) and states["conflict"] == 0, "incomplete audit")
    need(bp["ticks"] == sum(bp[k+suffix] for k in ("inflated", "affine")
                            for suffix in ("_columns", "_segments")), "tick accounting")
    return dict(revision=REV, input=details, totals=totals, a_rejections=ap,
                b_counts=bp, b_status=states, integer_trace_sha256=trace.hexdigest(),
                interval_trace_sha256=interval_trace.hexdigest(),
                weakest={k: scalar(p) for k, p in packet.items()})


if __name__ == "__main__":
    need(len(sys.argv) == 2 or sys.argv[2:] == ["--write"], "ZIP [--write]")
    result = audit(sys.argv[1])
    finish({"formal_evidence.json": pretty(result)}, len(sys.argv) == 3)
