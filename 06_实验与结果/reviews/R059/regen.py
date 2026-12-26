"""Independent in-memory public E018 replay. This CLI uses the published four development groups only."""
from functools import lru_cache
from hashlib import sha256
from itertools import count, product
import hmac
import json
import struct

from mpmath import mp

from public_check import locks
from review import require, TYPES, SHIFT64
from chord_review import independent

PUBLIC_DEV = bytes(range(32))
ARR = ("y", "z", "ideal_y", "ideal_z", "dy", "dz")


def serialize(obj):
    return (json.dumps(obj, ensure_ascii=True, allow_nan=False, separators=(",", ":"), sort_keys=True)
            + "\n").encode("ascii")


def digest(data):
    return sha256(data).hexdigest()


def integers(master, g, purpose):
    prefix = b"/".join((b"E018/psf_pairs/v1", struct.pack(">Q", g), purpose.encode(), b""))
    def blocks():
        for i in count():
            block = hmac.new(master, prefix+struct.pack(">Q", i), "sha256").digest()
            for offset in range(0, 32, 4):
                yield int.from_bytes(block[offset:offset+4])
    words = blocks()

    def draw(low, high):
        n = high-low+1
        threshold = 2**32-2**32 % n
        return low + next(v for v in words if v < threshold) % n
    return draw


def profiles(master, g):
    def radiance(edges, heights, waves=()):
        return dict(edges64=edges, values262144=[1024*u for u in heights], modes=list(waves))

    rnd = integers(master, g, "scene/step")
    position = rnd(-128, 128)
    low, high = rnd(16, 39), rnd(217, 240)
    step = radiance([position], [high, low] if rnd(0, 1) else [low, high])

    rnd = integers(master, g, "scene/mixed")
    base = rnd(120, 136)
    spectrum = [[amp, rnd(a, b), rnd(0, 767)] for amp, a, b in
                ((20, 32, 64), (16, 128, 192), (12, 264, 352), (10, 436, 576), (8, 640, 768))]
    boundary = rnd(-128, 128)
    jump = 8*(2*rnd(0, 1)-1)
    mixed = radiance([boundary], [base-jump, base+jump], [[a*1024, w, p] for a, w, p in spectrum])
    weak = dict(edges64=[boundary], values262144=[1024*base-jump, 1024*base+jump], modes=spectrum)
    flat = radiance([], [base])

    rnd = integers(master, g, "scene/segments")
    edges = [rnd(-24, 24)+i for i in range(-768, 769, 64)]
    first = rnd(0, 1)
    levels = [rnd(16, 39)+201*((i+first) % 2) for i in range(26)]
    segments = radiance(edges, levels)

    rnd = integers(master, g, "scene/crater")
    center, pitch, base = rnd(-32, 32), rnd(16, 32), rnd(120, 136)
    ramp = [0, 40, 68, 46, 12, -22, -40, -49, -52, -51, -46, -38, -29, -16, -10, -18, -11, 0]
    if rnd(0, 1):
        ramp.reverse()
    crater = radiance([center+pitch*j for j in range(-8, 9)], [base+j for j in ramp])
    return (step, mixed, segments, crater, weak, flat)


@lru_cache(maxsize=4096)
def gaussian_step(k, precision):
    # Exploit symmetry and integrate CDF from the smaller tail; no spatial cutoff.
    s = mp.mpf(3)/4
    x = -mp.mpf(abs(k))/64
    def integral(u):
        t = u/s
        phi = mp.exp(-t*t/2)/mp.sqrt(2*mp.pi)
        cdf = mp.erfc(-t/mp.sqrt(2))/2
        return u*cdf+s*phi, cdf
    r, dr = integral(x+.5)
    l, dl = integral(x-.5)
    return ((1-r+l if k > 0 else r-l), dr-dl)


def profile_samples(scene, delta):
    edges, heights = scene["edges64"], scene["values262144"]
    amplitudes = sum(abs(x[0]) for x in scene["modes"])
    require(min(heights) >= amplitudes and max(heights)+amplitudes <= 2**18 and
            len(heights) == len(edges)+1 and sorted(set(edges)) == edges, "global range")
    waves = []
    for amp, freq, phi in scene["modes"]:
        w = mp.mpf(freq)/128
        attenuation = mp.exp(-9*w*w/32)*mp.sinc(w/2)
        waves.append((amp*attenuation, w, mp.mpf(phi)/128))

    def binary(x):
        scaled = x*2**30  # radiance units are 2^-18, target units 2^-48
        point = int(mp.nint(scaled))
        require(abs(scaled-point) < mp.mpf(".5")-mp.mpf("1e-22"), "near rounding tie")
        return point / 2**48

    value, slope = [], []
    for j in range(-8, 9):
        coord = 64*j+delta
        cuts = [(mp.one, mp.zero)] + [gaussian_step(coord-u, mp.dps) for u in edges] + [(mp.zero, mp.zero)]
        flux, tangent = [], []
        for i, h in enumerate(heights):
            flux.append(h*(cuts[i][0]-cuts[i+1][0]))
            tangent.append(h*(cuts[i][1]-cuts[i+1][1]))
        for amp, w, phi in waves:
            angle = w*coord/64+phi
            flux.append(amp*mp.cos(angle))
            tangent.append(-amp*w*mp.sin(angle))
        value.append(binary(mp.fsum(flux)))
        slope.append(binary(mp.fsum(tangent)))
    return value, slope


def groups(master, n):
    with mp.workdps(60):
        for g in range(n):
            worlds = []
            for level, scene in zip(TYPES, profiles(master, g), strict=True):
                family = "mixed" if level in ("weak", "flat") else level
                rng = integers(master, g, "noise/"+family)
                errors = [[rng(-3072, 3072) for _ in range(17)] for _ in (1, 2)]
                meta = dict(version=1, group=g, scene=scene, noise4096=errors)
                y, dy = profile_samples(scene, 0)
                for shift in SHIFT64:
                    z, dz = profile_samples(scene, shift)
                    for eps in (2**-28, 2**-10):
                        a, b = [[value+q*eps/4096 for value, q in zip(vector, err, strict=True)]
                                for vector, err in zip((y, z), errors, strict=True)]
                        worlds.append(dict(level=level, d=shift/64, eps=eps, metadata=meta, y=a, z=b,
                                           ideal_y=y, ideal_z=z, dy=dy, dz=dz))
            yield worlds


def replay(master, n, dev, visit=None):
    """Rebuild digests only. A future disclosed seed must match the frozen public commitment."""
    sources = locks()
    if dev:
        require(master == PUBLIC_DEV and 1 <= n <= 4, "development only")
    else:
        from public_check import R
        commitment = json.loads((R/"commitment.json").read_bytes())
        require(len(master) == 32 and master != PUBLIC_DEV and n == 64
                and digest(master) == commitment["seed_sha256"], "unregistered master")
    truth_digest, group_digests, requests = sha256(), sha256(), []
    prefix = ("E018/psf_batch/v1/"+("dev" if dev else "formal")+f"/{n}/").encode()
    for g, scenes in enumerate(groups(master, n)):
        one = sha256()
        for c, item in enumerate(scenes):
            truth_digest.update(serialize(dict(group=g, case=c, **item)))
            one.update(serialize({k: item[k] for k in ("level", "d", "eps", "metadata")}))
            for field in ARR:
                one.update(struct.pack("<17d", *item[field]))
            for m in (4, 8):
                rank = hmac.new(master, prefix+bytes([g, c, m]), "sha256").digest()
                y, z = (item[k][8-m:9+m] for k in ("y", "z"))
                requests.append((rank, g, c, m, y, z, item["eps"], item["d"]))
        group_digests.update(one.digest())
    require(len({row[0] for row in requests}) == n*144, "order collision")
    mapping, index, obs, unique = {}, sha256(), sha256(), {}
    for k, (_, g, c, m, y, z, eps, d) in enumerate(sorted(requests), 1):
        identifier = f"{k:04d}"
        mapping[identifier] = dict(group=g, case=c, m=m)
        index.update(struct.pack("<HB", k, len(y)))
        payload = struct.pack(f"<{2*len(y)+1}d", *y, *z, eps)
        obs.update(payload)
        if payload not in unique:
            unique[payload] = independent(y, z, eps)
        chord = unique[payload]
        require(chord[0] <= d <= chord[1], "chord missed replay")
        if visit:
            visit(identifier, g, c, m, payload, chord)
    image = digest(serialize({"dev": dev, "index.bin": index.hexdigest(), "requests.bin": obs.hexdigest()}))
    private = digest(serialize(dict(version="E018/psf_batch/v1", dev=dev, group_count=n, image_pin=image,
                                    files={"worlds.jsonl": truth_digest.hexdigest(), "seed.bin": digest(master),
                                           "mapping.json": digest(serialize(mapping))})))
    copies = {}
    for path, checksum in sources.items():
        directory, filename = path.split("/")[-2:]
        if filename in ("predict18.py", "chord18.py"):
            copies["code/"+filename] = checksum
        if (directory in ("psf_motion_cone", "psf_proposals", "psf_displacement")
                or (directory == "psf_batch" and filename != "custody.py")):
            copies["code/"+directory+"/"+filename] = checksum
    require(len(copies) == 11, "predictor inventory")
    job = digest(serialize(dict(schema="E018.isolated.1", dev=dev, groups=n, image_pin=image, prediction=copies)))
    rec = dict(dev=dev, groups=n, private=private, image=image, job=job, seed_sha256=digest(master))
    return dict(groups_sha256=group_digests.hexdigest(), input_sha256=digest(serialize(rec)), input=rec,
                requests=len(requests), distinct_observations=len(unique))


def development():
    result = replay(PUBLIC_DEV, 4, True)
    require(result["groups_sha256"] == "ca1241f2dc10fe55e93ef92ad3c139404bddf7cdffdf5e2d8a78ff4ceeea09c3",
            "public world reconstruction")
    require(result["input_sha256"] == "956caf48d2b0d387c97cd695ae76d42b52f696e52210f0a0646f0c56cc6f8bab",
            "development input reconstruction")
    return result


if __name__ == "__main__":
    print(json.dumps(development(), indent=2))
