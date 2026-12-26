"""Signed array bundles and a complete ordered manifest. No fitting or truth access."""
from common import (ARMS, CFG, FLOAT, SHAPE, decode, encoded, hex64, np, parse, put,
                    read_frame, require, sha, signature)
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

PREFIX = b"E009-pack-v1\0"
SEAL = b"E009-complete-v1\0"
PAYLOAD = int(np.prod(SHAPE))*FLOAT.itemsize
FIELDS = {"input_release", "job_sha", "position", "shard", "order", "start_sha", "z0_sha",
          "checks", "arms", "peak_bytes", "setup_ns"}
LIMITS = dict(cut_max_px=1.e-6, flat_max_gray=2.e-6, z_fd_error=1.e-7,
              gray_fd_error=1.e-7, gain_cube_first_step_max_m=1.e-6)


def validate_checks(values):
    require(set(values) == set(LIMITS) and all(type(values[k]) in (int, float)
            and 0 <= values[k] <= bound for k, bound in LIMITS.items()), "analytic check failed")


def map_hashes(pair):
    return [sha(z.tobytes()) for z in pair]


def header_base(release, job, position):
    return dict(input_release=release, job_sha=job["job_sha"], position=position,
                shard=position % CFG["workers"], order=job["order"])


def pack(key, header, maps):
    require(maps.shape == SHAPE and maps.dtype == FLOAT, "invalid grid layout")
    meta = encoded(header)
    body = len(meta).to_bytes(4, "little") + meta + maps.tobytes()
    return key.sign(PREFIX+body) + body


def unpack(public, data, release, job, position):
    require(68+PAYLOAD < len(data) <= 68+PAYLOAD+65536, "wrong bundle length")
    public.verify(data[:64], PREFIX+data[64:])
    end = 68 + int.from_bytes(data[64:68], "little")
    require(end+PAYLOAD == len(data), "wrong payload length")
    head = decode(data[68:end])
    require(set(head) == FIELDS, "invalid prediction fields")
    for k, v in header_base(release, job, position).items():
        require(encoded(head[k]) == encoded(v), "unexpected job binding")
    require(hex64(head["start_sha"]) and hex64(head["z0_sha"]), "initialization not committed")
    validate_checks(head["checks"])
    require(all(type(head[k]) is int and head[k] > 0 for k in ("peak_bytes", "setup_ns")),
            "invalid timing or memory")
    require(len(head["arms"]) == len(ARMS), "missing arm")
    maps = np.frombuffer(data, dtype=FLOAT, offset=end).reshape(SHAPE)
    for arm, row, pair in zip(ARMS, head["arms"], maps, strict=True):
        require(set(row) == {"status", "fit_ns", "maps"} and type(row["fit_ns"]) is int
                and row["fit_ns"] > 0 and row["maps"] == map_hashes(pair), "invalid arm")
        if row["status"] == "ok":
            require(np.isfinite(pair).all() and np.max(abs(pair)) <= 3, "bad finite grid")
            if arm[0] == "none" and arm[-1] == 0:
                require(all(d == head["z0_sha"] for d in row["maps"]), "negative control drift")
        else:
            require(row["status"] == "numeric" and np.isnan(pair).all(), "unaccounted failure")
    return head, maps


def public_key(index):
    return Ed25519PublicKey.from_public_bytes(bytes.fromhex(index["public_key"]))


def path_for(pred, job):
    return pred/(job["id"]+".pack")


def inspect(index, inbox, pred, *, resume=False, signing_key=None):
    """Validate complete bundles, or only contiguous committed prefixes on recovery."""
    release, jobs = signature(index), index["jobs"]
    public = public_key(index)
    seal = pred/"seal.json"
    sealed = seal.exists()
    recovery = resume and not sealed
    files = {p.name for p in pred.iterdir()} if pred.exists() else set()
    expected = {path_for(pred, j).name for j in jobs} | {seal.name}
    if recovery:
        require(files <= expected | {s+".part" for s in expected}, "foreign file")
    else:
        require(files == expected - (set() if sealed else {seal.name}), "incomplete or extra files")
    hashes, missing, failed, peak, fit_ns, setup_ns = [], [], 0, 0, 0, 0
    workers = CFG["workers"]
    gaps = set()
    for pos, job in enumerate(jobs):
        read_frame(inbox, job)
        path = path_for(pred, job)
        if not path.exists():
            require(recovery, "missing prediction")
            gaps.add(pos % workers)
            missing.append(pos)
            continue
        require(pos % workers not in gaps and path.name+".part" not in files, "invalid resume order")
        data = path.read_bytes()
        head, _ = unpack(public, data, release, job, pos)
        hashes.append([job["id"], job["job_sha"], sha(data)])
        peak = max(peak, head["peak_bytes"])
        setup_ns += head["setup_ns"]
        failed += sum(r["status"] != "ok" for r in head["arms"])
        fit_ns += sum(r["fit_ns"] for r in head["arms"])
    if recovery:
        return missing
    content = dict(study="E009", input_release=release, predictions=hashes)
    if not sealed:
        require(signing_key is not None, "missing final signature")
        sig = signing_key.sign(SEAL+encoded(content)).hex()
        put(seal, encoded(dict(manifest=content, signature=sig)))
    actual = parse(seal)
    require(set(actual) == {"manifest", "signature"} and actual["manifest"] == content,
            "manifest mismatch")
    public.verify(bytes.fromhex(actual["signature"]), SEAL+encoded(content))
    if resume:
        return []
    return dict(study="E009", phase=index["phase"], freeze=index["freeze"], input_release=release,
                prediction_root=signature(actual), jobs=len(hashes), signed_arms=len(hashes)*len(ARMS),
                numeric_failures=failed, max_worker_bytes=peak, sum_fit_seconds=fit_ns/1.e9,
                sum_setup_seconds=setup_ns/1.e9)
