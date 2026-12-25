"""One serial CPU run. No path arguments, no image readers. Default mode verifies replay."""
import argparse
import base64
import csv
import hashlib
import io
import json
import sys
import time
import zlib

from stimuli import (HERE, REV, BLOBS, PITCH, PRIMARY, BAND, bases, design, metadata,
                     np, observations, original, region)
from controls import probe, secondary


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def json_bytes(obj):
    return (json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False)+"\n").encode()


def csv_bytes(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("ascii")


def rms(x):
    return float(np.sqrt(np.mean(x*x)))


def encode(x):
    return base64.b64encode(zlib.compress(x.astype("<f8").tobytes(), 9)).decode("ascii")


def unpack(data):
    return np.frombuffer(zlib.decompress(base64.b64decode(data)), "<f8").reshape(24, 24)


def call(mod, imgs, s, solver, steps, scale):
    if solver in ("original", "regularizer"):
        return mod.refine(imgs, np.zeros_like(imgs[0]), s, PITCH, photo=(solver == "original"), steps=steps)
    if solver not in ("replica", "mass") or steps != 40:
        raise ValueError("unknown configuration")
    return secondary(mod, imgs, s, solver, scale)


def metrics(rid, spec, imgs, s, err, r):
    h = r["residual_m"]
    a, b = r["valid"], r["usable"]
    if not np.isfinite(h).all() or h.shape != imgs.shape[1:]:
        raise ValueError("invalid output")
    c = region(h)
    row = dict(id=rid, **spec, d_length=float(np.linalg.norm(s[1]-s[0])),
               input_sha256=digest(imgs.astype("<f8").tobytes()+s.astype("<f8").tobytes()),
               height_sha256=digest(h.astype("<f8").tobytes()),
               masks_sha256=digest(np.packbits(np.stack((a, b))).tobytes()),
               analytic_err=err, pair_rms=rms(region(imgs[1]-imgs[0])),
               gain1=float(r["gain"][0]), gain2=float(r["gain"][1]),
               valid=int(a.sum()), usable=int(b.sum()),
               core_valid=int(region(a).sum()), core_usable=int(region(b).sum()),
               mean_m=float(c.mean()), sd_m=float(c.std()), rms_m=rms(c), max_abs_m=float(abs(c).max()),
               rmse_m=rms(c-spec["height"]), center2_rmse_m=rms(region(h, 2)-spec["height"]),
               full_valid_sd_m=float(h[a].std()) if a.any() else None,
               full_valid_rmse_m=rms(h[a]-spec["height"]) if a.any() else None)
    for size in (16, 32, 40):
        sub = region(h, size)
        row.update({f"sd{size}_m": float(sub.std()), f"rmse{size}_m": rms(sub-spec["height"]),
                    f"usable{size}": int(region(b, size).sum())})
    return row


def run(mod, quick=False):
    meta = metadata()
    vectors = bases(meta)
    rows, fields, fd = [], {}, []
    refs, weak = {}, {}
    for i, spec in enumerate(design()):
        family, axis, phase = (spec[k] for k in ("family", "axis", "phase"))
        if quick and family not in ("main", "regularizer", "replica", "mass"):
            continue
        imgs, s, err = observations(spec, vectors)
        r = call(mod, imgs, s, spec["solver"], spec["steps"], spec["scale"])
        rid = f"S{i:03d}"
        row = metrics(rid, spec, imgs, s, err, r)
        h = r["residual_m"]
        if family == "main":
            refs[axis, phase] = h.copy()
            fd.extend(probe(mod, spec, imgs, s, vectors))
        if family in ("main", "regularizer", "replica", "mass"):
            fields[rid] = encode(region(h))
        if family in ("weak", "along_only"):
            weak[axis, family, spec["signal"], spec["height"]] = region(h)
        ref = refs[axis, phase if family != "period" else 0]
        row["minus_main_rmse_m"] = rms(region(h)-region(ref))
        row["minus_main_full_max_m"] = float(abs(h-ref).max()) if h.shape == ref.shape else None
        row["rot90_minus_H_rms_m"] = (rms(region(h)-np.rot90(region(refs["H", phase]), -1))
                                       if axis == "V" and family == "main" else None)
        rows.append(row)
        if time.process_time() > 3000:
            raise RuntimeError("CPU time guard")
        if (i+1) % 50 == 0:
            print(i+1, "configurations processed", flush=True)
    pairs = []
    for (axis, family, signal, height), flat in weak.items():
        if height:
            continue
        hi, lo = (weak[axis, family, signal, j] for j in (.4, -.4))
        even, odd = .5*(hi+lo), .5*(hi-lo)
        pairs.append(dict(axis=axis, family=family, signal=signal, flat_sd_m=float(flat.std()),
                          even_mean_m=float(even.mean()), even_sd_m=float(even.std()),
                          even_minus_flat_rms_m=rms(even-flat), odd_mean_m=float(odd.mean()),
                          odd_sd_m=float(odd.std()), odd_gain=float(odd.mean()/.4),
                          odd_rmse_m=rms(odd-.4), plus_rmse_m=rms(hi-.4), minus_rmse_m=rms(lo+.4)))
    info = dict(revision=REV, sources=BLOBS, primary=PRIMARY.tolist(), band=BAND.tolist(), meta=meta,
                python=sys.version.split()[0], torch=mod.torch.__version__, numpy=np.__version__,
                threads=[mod.torch.get_num_threads(), mod.torch.get_num_interop_threads()])
    result = {"geometry.json": json_bytes(info), "measurements.csv": csv_bytes(rows),
              "derivatives.csv": csv_bytes(fd), "cores.json": json_bytes(fields)}
    if not quick:
        result["pairs.csv"] = csv_bytes(pairs)
    return result


def manifest(result):
    return {name: digest(blob) for name, blob in result.items()}


def verify():
    seal = json.loads((HERE/"seal.json").read_bytes())
    names = ("geometry.json", "measurements.csv", "derivatives.csv", "cores.json", "pairs.csv")
    if seal != manifest({key: (HERE/key).read_bytes() for key in names}):
        raise ValueError("stored bytes do not match seal")


def main():
    start = time.perf_counter()
    p = argparse.ArgumentParser()
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--seal", action="store_true")
    modes.add_argument("--primary", action="store_true")
    args = p.parse_args()
    if args.seal:
        if any((HERE/name).exists() for name in ("seal.json", "geometry.json", "measurements.csv",
                                                 "cores.json", "pairs.csv", "derivatives.csv")):
            raise FileExistsError("existing measurements")
    else:
        verify()
    result = run(original(), args.primary)
    if args.seal:
        result["seal.json"] = json_bytes(manifest(result))
        for key, blob in result.items():
            with (HERE/key).open("xb") as f:
                f.write(blob)
    else:
        for key, blob in result.items():
            saved = (HERE/key).read_bytes()
            if args.primary and key == "measurements.csv":
                saved = csv_bytes([r for r in csv.DictReader(io.StringIO(saved.decode()))
                                   if r["family"] in ("main", "regularizer", "replica", "mass")])
            if saved != blob:
                raise ValueError(f"replay difference in {key}")
    print("Sealed" if args.seal else "Verified", "primary" if args.primary else "all",
          f"wall_s={time.perf_counter()-start:.2f} process_s={time.process_time():.2f}")


if __name__ == "__main__":
    main()
