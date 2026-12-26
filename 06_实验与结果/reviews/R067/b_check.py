"""Untrusted E021 B certificate verification. No imports from A, B, SciPy or the generator."""
from __future__ import annotations

from fractions import Fraction as F
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import lcm
from numbers import Integral, Real
from pathlib import Path

FILE = Path(__file__).resolve().parent.parent/"R062/bounds.py"
if sha256(FILE.read_bytes()).hexdigest() != "afecfde61414f21bd8c40cde28e8671503d4e29ac2593639500d8c4c07463fa0":
    raise ValueError("R062 independent kernel changed")
spec = spec_from_file_location("r062_algebra", FILE)
ref = module_from_spec(spec)
spec.loader.exec_module(ref)
D, H, S = ref.D, ref.H, ref.S
CAP = {"inflated": 6, "affine": 18, "difference": 18}
FULL = (1 << D)-1


def need(condition, note):
    if not condition:
        raise ValueError(note)


def decode(raw):
    def unique(fields):
        need(len(fields) == len(dict(fields)), "duplicate field")
        return dict(fields)
    return json.loads(raw, object_pairs_hook=unique, parse_constant=invalid)


def invalid(token):
    raise ValueError("nonfinite "+token)


def unit(v):
    need(isinstance(v, Real) and not isinstance(v, bool), "expected real number")
    if isinstance(v, Integral):
        return int(v), 1
    try:
        p, q = v.as_integer_ratio()
        need(isinstance(p, Integral) and isinstance(q, Integral) and int(q) > 0, "invalid ratio")
        return int(p), int(q)
    except (AttributeError, OverflowError, TypeError) as exc:
        raise ValueError("invalid scalar") from exc


def observations(y, z, eps):
    need(len(y) == len(z) and len(y) in (9, 17), "width")
    vals = list(map(unit, (*y, *z, eps)))
    scale = lcm(8, *(d for _, d in vals))
    data = [p*(scale//q) for p, q in vals]
    need(data[-1] >= 0, "negative epsilon")
    return data[:-1], data[-1], scale


def equals(values, target, scale):
    need(type(values) is list and len(values) == 2, "two bounds required")
    for v, t in zip(values, target, strict=True):
        need(type(v) in (float, int), "numeric endpoint")
        p, q = unit(v)
        need(p*scale == t*q, ("wrong endpoint", v, t, scale))


def remaining(mask):
    # Each bit represents an open elementary interval. Every certified cut is closed.
    free = FULL ^ mask
    if not free:
        return "conflict", (-1024, 1024)
    l = (free & -free).bit_length()-1
    return ("unknown" if free & 1 and free >> 2047 else "bounded"), (l-1024, free.bit_length()-1024)


def gain(v, e, scale, ends):
    # Eliminate b by testing all lower/upper pairs; compare rational slopes by cross-products.
    n = len(v)//2
    d = 9*D
    unit_scale = d*scale
    pad = e*d+5*max(map(abs, ends))*scale
    lowers = [(-unit_scale//8, 0)]
    uppers = [(unit_scale//8, 0)]
    whole = (3 << 38, 5 << 38)
    for y, z in zip(v[:n], v[n:], strict=True):
        left, right = max(0, d*y-pad), min(unit_scale, d*y+pad)
        if right < left:
            return whole
        lowers.append(((z-e)*d, right))
        uppers.append(((z+e)*d, left))
    l, ld, h, hd = 3, 4, 5, 4
    for x, a in lowers:
        for z, b in uppers:
            u, w = x-z, a-b
            if w > 0 and u*ld > l*w:
                l, ld = u, w
            elif w < 0 and (-u)*hd < h*(-w):
                h, hd = -u, -w
            elif not w and u > 0:
                return whole
    if l*hd > h*ld:
        return whole
    return (l << 40)//ld, -((-h << 40)//hd)


def lower15(c, kind, v, e, scale):
    """Return 15*scale times the guaranteed lower observation support and two masses."""
    n = len(v)//2
    need(type(c) is list and len(c) == 2*n and all(type(k) is int for k in c), "integer column")
    p, q = c[:n], c[n:]
    a, b = sum(map(abs, p)), sum(map(abs, q))
    need(1 <= a+b <= 1 << 23, "column mass")
    y = sum(k*x for k, x in zip(p, v[:n], strict=True))-a*e
    z = sum(k*x for k, x in zip(q, v[n:], strict=True))-b*e
    if kind == "inflated":
        low = 15*(y+z-3*(scale//8)*b)
    else:
        need(kind == "affine" or (kind == "difference" and sum(q) == 0), "nonzero offset coefficient")
        # Enumerate all four calibration corners (1/g, -b/g) after the noise minimum.
        low = 15*y+min(t*(z+s*sum(q)*(scale//8)) for t in (12, 20) for s in (-1, 1))
    return low, a, b


def separate(c, kind, ticks, scaled):
    v, e, scale = scaled
    lower, a, b = lower15(c, kind, v, e, scale)
    mass = a+b
    need(type(ticks) is list and 2 <= len(ticks) <= 512 and
         all(type(t) is int and -1024 <= t <= 1024 for t in ticks)
         and all(x < y for x, y in zip(ticks, ticks[1:])), "partition")
    sums = ref.supports(c, ticks)
    pad = ((2*(len(v)//4+9)) << 26)+1+(9 << 35)
    room = lower*mass*(1 << 56)
    gaps = []
    for j, (l, r) in enumerate(zip(ticks, ticks[1:])):
        upper = ((max(sums[j:j+2])*mass << 18)+pad*mass**2
                 + (9*a*b*(r-l)**2 << 29))
        gap = room-15*scale*upper
        need(gap > 0, ("unproved closed segment", j, l, r, gap))
        gaps.append(gap)
    return sums, gaps, 15*scale*mass**2*(1 << 56)


def verify(y, z, eps, certificate, *, expected_mode="affine", search_shape=True, observe=None):
    """Check every closed deletion. Return exact dyadic rationals and the gain diagnostic.

    search_shape additionally enforces necessary conditions for this predictor's history.
    A caller must bind observations and outputs separately. A valid proof cannot establish
    that a particular optimizer produced these columns or exhausted its budget.
    """
    c = decode(certificate) if isinstance(certificate, (str, bytes)) else certificate
    need(type(c) is dict and set(c) == {"version", "mode", "status", "interval", "inflated", "gain", "cuts"}
         and c["version"] == "E021.affine_dual.1", "envelope")
    mode, cuts = c["mode"], c["cuts"]
    need(type(mode) is str and mode in CAP and mode == expected_mode, "unexpected mode")
    need(type(cuts) is list and len(cuts) <= 24, "cut inventory")
    data = observations(y, z, eps)
    counts = dict.fromkeys(CAP, 0)
    all_mask = base_mask = used = 0
    left, right = -1024, 1024
    for i, item in enumerate(cuts):
        need(type(item) is dict and set(item) == {"column", "kind", "ticks"}, "cut fields")
        kind, ticks, col = item["kind"], item["ticks"], item["column"]
        need(type(kind) is str and (kind == mode or (mode == "affine" and kind == "inflated")), "cut kind")
        need(type(ticks) is list, "ticks")
        counts[kind] += 1
        used += len(ticks)
        need(counts[kind] <= CAP[kind] and used <= 512, "budget")
        sums, gaps, den = separate(col, kind, ticks, data)
        if search_shape:
            if kind == "inflated":
                need(counts["affine"] == 0 and used <= 128, "inflated prefix")
            need(left <= ticks[0] < ticks[-1] <= right, "overlap")
            if ticks[0] == left:
                left = ticks[-1]
            elif ticks[-1] == right:
                right = ticks[0]
            else:
                raise ValueError("detached cut")
        for lo, hi in zip(ticks, ticks[1:]):
            bits = ((1 << (hi-lo))-1) << (lo+1024)
            all_mask |= bits
            if kind == "inflated":
                base_mask |= bits
        if observe is not None:
            observe(i, item, sums, gaps, den)
    status, ends = remaining(all_mask)
    need(c["status"] == status, "status")
    equals(c["interval"], ends, D)
    gain_ticks = gain(*data, ends)
    equals(c["gain"], gain_ticks, 1 << 40)
    base = None
    if mode == "difference":
        need(c["inflated"] is None, "difference baseline")
    else:
        base = remaining(base_mask)[1]
        equals(c["inflated"], base, D)
        if status != "conflict":
            need(base[0] <= ends[0] <= ends[1] <= base[1], "baseline nesting")
    return dict(interval=tuple(F(v, D) for v in ends), status=status,
                inflated=tuple(F(v, D) for v in base) if base is not None else None,
                gain=tuple(F(v, 1 << 40) for v in gain_ticks))


def check_record(y, z, eps, wire, pin, *, observe=None):
    """Bind one INTERFACE21 record to a caller-supplied *external* SHA-256.

    Check B and joint arithmetic. Does not check A exclusions or whether pin is authentic.
    This wire contract is for binary64 inputs. Use verify for arbitrary rational evidence.
    """
    import struct
    need(type(wire) is bytes and type(pin) is str and sha256(wire).hexdigest() == pin, "record pin")
    doc = decode(wire)
    need(type(doc) is dict and set(doc) == {"input_sha256", "v"} and
         (json.dumps(doc, sort_keys=True, ensure_ascii=True, separators=(",", ":"),
                     allow_nan=False)+"\n").encode("ascii") == wire, "record encoding")
    vals = [*y, *z, eps]
    for value in vals:
        p, q = unit(value)
        i, j = float(value).as_integer_ratio()
        need(p*j == i*q, "lossy binary64 input")
    raw = struct.pack("<"+"d"*len(vals), *vals)
    need(doc["input_sha256"] == sha256(raw).hexdigest(), "input mismatch")
    body = doc["v"]
    need(type(body) is dict and set(body) == {"a_inflated", "a_pair", "a_shared", "dual", "joint"},
         "record fields")
    b = verify(y, z, eps, body["dual"], observe=observe)
    need(b["status"] != "conflict", "model conflict")
    for name in ("a_inflated", "a_pair", "a_shared", "joint"):
        pair = body[name]
        need(type(pair) is list and len(pair) == 2 and all(type(t) in (int, float) for t in pair)
             and -.5 <= pair[0] <= pair[1] <= .5, name)
    lo, hi = b["interval"]
    l, h = body["a_shared"]
    need([max(F(l), lo), min(F(h), hi)] == body["joint"], "closed intersection")
    return b
