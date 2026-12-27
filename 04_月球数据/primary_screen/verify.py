"""Independent synthetic verification and replay. No file-backed observations."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from primary_reader import PIDS, VALID_MIN
from primary_reader.spec import SCALE
from primary_screen import screen, panel, plan_windows
from primary_screen.synthetic import CASES, blocks, cameras


def check(value, message):
    if not np.all(value):
        raise AssertionError(message)


def oracle(k, pair, heights):
    """Re-evaluate artificial sensor directly from integer codes. All north rows are integral."""
    corrs, stds = [], []
    for axis in ((-64, -44, -20, 0, 20, 44, 64), (-54, -32, -10, 10, 32, 54)):
        x, y = np.meshgrid(axis, axis)
        signals, spreads = [], []
        ok = np.ones(len(heights), bool)
        for j, p in enumerate(PIDS):
            b = pair[p]
            u = 2520-3*x.ravel()/2+(.5-j)*heights[:, None]
            v = 26000+384*k+3*y.ravel()//2
            row = v-b.window.line0
            col = np.floor(u).astype(int)-b.window.sample0
            weight = u-np.floor(u)
            check((row >= 0) & (row < b.raw.shape[0]), "row")
            check((col >= 0) & (col+1 < b.raw.shape[1]), "column")
            r, t = b.raw[row, col].astype(float), b.raw[row, col+1].astype(float)
            ok &= np.all((r >= VALID_MIN) & ((weight == 0) | (t >= VALID_MIN))
                         & (u >= 26) & (u <= 5017), axis=1)
            image = ((t-r)*weight+r)*SCALE
            z = image-image.mean(axis=1)[:, None]
            length = np.linalg.norm(z, axis=1)
            signals.append(z/np.where(length > 0, length, 1.)[:, None])
            spreads.append(length/len(axis))
        corrs.append(np.where(ok, np.einsum("ij,ij->i", *signals), np.nan))
        stds.append(np.where(ok, np.minimum(*spreads), np.nan))
    return np.array(corrs).T, np.array(stds).T


def fine_check(s, pair):
    """Check ALL nominal nodes and three distinct inner points in each adjacent gap."""
    n, hits, off = 0, 0, 0
    for start in range(0, len(s.h), 512):
        i = np.arange(start, min(start+512, len(s.h)))
        corr, std = oracle(s.k, pair, s.h[i])
        active = np.isfinite(std).all(axis=1) & (std.min(axis=1) >= .003)
        check(active == np.isfinite(s.score[i]), "texture/mask mismatch")
        check(np.abs(corr[active]-s.corr[i][active]) < 1e-11, "independent score mismatch")
        check(np.abs(std[active]-s.contrast[i][active]) < 1e-11, "contrast mismatch")
        i = i[i+1 < len(s.h)]
        for part in (.25, .5, .75):
            h = (1.-part)*s.h[i]+part*s.h[i+1]
            q = i+int(part > .5)
            r, d = oracle(s.k, pair, h)
            valid = np.isfinite(d).all(axis=1)
            strong = valid & (d >= .003).all(axis=1)
            winner = strong & (r >= .96).all(axis=1)
            check(s.possible[q][winner], "dropped between-grid witness")
            check(s.possible[q][~valid], "dropped missing position")
            check(d[valid] <= s.max_contrast[q][valid]+1.e-12, "contrast enclosure")
            check(r[strong] <= s.upper[q][strong]+1.e-12, "correlation enclosure")
            n += len(q)
            hits += int(winner.sum())
            off += int((winner & ~(s.score[q] >= .96)).sum())
    return dict(inner=n, high_inner=hits, high_nearest_below=off)


def fingerprint(s):
    digest = sha256()
    for a in (s.h, s.score, s.corr, s.contrast, s.upper, s.max_contrast, s.flags, s.possible):
        q = np.nan_to_num(a.astype(float), nan=-10., posinf=10., neginf=-11.)
        digest.update(np.rint(q*1e9).astype("<i8").tobytes())
    for intervals in (s.peaks, s.high):
        digest.update(np.asarray(intervals, dtype="<i8").tobytes())
    return digest.hexdigest()


def record(s):
    return dict(nodes=len(s.h), domain=s.h[[0, -1]].tolist(), status=s.status,
                reasons=s.reasons, peaks=len(s.peaks),
                high=len(s.high), high_ranges=[(float(s.h[i]), float(s.h[j])) for i, j in s.high],
                spans=s.spans, possible=int(s.possible.sum()),
                unknown=int(np.count_nonzero(s.flags.any(axis=1))), sha256_1e9=fingerprint(s))


def stress():
    """Same frozen observation. Do not select a preferred shift from these profiles."""
    k = -4
    pair = blocks(k)
    cases = []
    offsets = (-100., -4., 0., .25, 4., 100.)
    result = panel(k, cameras(), pair, [((e, 0.), (-e, 0.)) for e in offsets])
    check(result.status == "reject" and "no_shared_interval" in result.reasons, "gauge missed")
    for e, s in zip(offsets, result.scans, strict=True):
        target = 12+3*e
        check(any(a <= target <= b for a, b in s.spans), "registration equivalence lost")
        info = record(s)
        cases.append(dict(e1=e, e2=-e, equivalent_m=target, **info))
    print("panel", result.status, result.reasons)
    return cases


def main():
    out, perf = {}, {}
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        check(os.getenv(key) == "1", "limit "+key)
    clocks = [0., 0., 0.]
    for k in range(-7, 8):
        t = perf_counter()
        pair = blocks(k)
        for pid, box in plan_windows(k, cameras()).items():
            src = pair[pid].window
            check(src.line0 <= box.line0 < box.line1 <= src.line1 and
                  src.sample0 <= box.sample0 < box.sample1 <= src.sample1, "synthetic support")
        clocks[0] += perf_counter()-t
        t = perf_counter()
        s = screen(k, cameras(), pair)
        clocks[1] += perf_counter()-t
        case = CASES[k+7]
        info = record(s)
        t = perf_counter()
        fine = fine_check(s, pair)
        clocks[2] += perf_counter()-t
        check(all(any(a <= c <= b for a, b in s.spans) for c in case.expected), "expected retained")
        if case.name in {"period64", "twin", "masked_twin", "saturation", "weak", "edge",
                         "between", "ramp", "lighting"}:
            check(s.status == "reject", case.name)
        if case.name == "between":
            q, d = oracle(k, pair, np.array([.25, 1000.]))
            check(np.all(q > .99999999999) and np.all(d >= .003), "planted pair")
            check(len(s.high) == 1 and len(s.spans) > 1, "did not expose grid alias")
        if case.name == "twin":
            check(len(s.high) == 2 and "multiple_or_tied_peaks" in s.reasons, "twin lost")
        if case.name == "masked_twin":
            check(len(s.high) == 1 and "unknown_support" in s.reasons, "mask false uniqueness")
        out[str(k)] = dict(name=case.name, **info, **fine,
                           packed=[pair[p].packed_sha256 for p in PIDS])
        print(k, case.name, info["status"], len(s.spans), info["high"], fine, flush=True)
        del pair, s
    t = perf_counter()
    shifts = stress()
    perf["registration_s"] = round(perf_counter()-t, 5)
    perf.update(zip(("generate_s", "screen_s", "oracle_s"), [round(x, 5) for x in clocks]))
    if os.name == "nt":
        import psutil
        perf["process_peak_bytes"] = int(psutil.Process().memory_info().peak_wset)
    totals = {key: sum(v[key] for v in out.values())
              for key in ("nodes", "inner", "high_inner", "high_nearest_below", "possible", "unknown")}
    totals["reject"] = sum(v["status"] == "reject" for v in out.values())
    print("summary", totals, perf)
    return {"totals": totals, "windows": out, "registration": shifts}, perf


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    create = parser.parse_args().record
    result, timing = main()
    for key, data in (("outcome", result), ("timing", timing)):
        path = HERE/(key+".json")
        text = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":"))+"\n"
        if create and not path.exists():
            with path.open("x", encoding="ascii", newline="\n") as f:
                f.write(text)
        if key == "outcome":
            check(path.read_text("ascii") == text, "replay differs")
