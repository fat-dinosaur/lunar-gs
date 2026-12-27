"""Check the published grid, table rows and unit conversions in the HTML with stdlib."""
import csv
from hashlib import sha256
import json
from math import fsum, isclose, isfinite
from pathlib import Path
import re
import struct

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(a, b, tol=1e-14):
    require(isclose(a, b, rel_tol=0, abs_tol=tol), f"{a} != {b}")


def rows(name):
    return list(csv.DictReader((SOURCE / name).read_text(encoding="utf8").splitlines()))


def detrend(x):
    # Direct scalar normal equations on the symmetric grid, independent of NumPy.
    e = [(k % 65 - 32) * 1.5 for k in range(len(x))]
    n = [(32 - k // 65) * 1.5 for k in range(len(x))]
    mean = fsum(x) / len(x)

    def slope(axis):
        return fsum(z * w for z, w in zip(x, axis)) / fsum(w * w for w in axis)

    a, b = slope(e), slope(n)
    return [v - mean - a*i - b*j for v, i, j in zip(x, e, n)]


def mse(error):
    h = fsum(z*z for z in error) / 4225
    footprint = [fsum(error[(i+y)*65+j+x] for x in range(3) for y in range(3)) / 9
                 for i in range(63) for j in range(63)]
    pairs = [(footprint[a*63+b+4] - footprint[a*63+b])**2
             for a in range(63) for b in range(59)]
    pairs += [(footprint[(a+4)*63+b] - footprint[a*63+b])**2
              for b in range(63) for a in range(59)]
    require(len(pairs) == 7434, "footprint pairs")
    return h, fsum(pairs) / len(pairs)


def verify():
    html = (HERE / "E027-0658.html").read_text(encoding="utf8")
    payload = html.split('<script id="payload" type="application/json">')[1].split("</script>")[0]
    d = json.loads(payload)
    index = (SOURCE / "source.json").read_bytes()
    rec = json.loads(index)
    require(d["indexSha256"] == sha256(index).hexdigest() and d["meta"] == rec, "index")
    for name, digest in rec["derived_sha256"].items():
        require(sha256((SOURCE / name).read_bytes()).hexdigest() == digest, name)
    for key in ("x", "t", "ep", "ef", "w"):
        require(len(d[key]) == (3721 if key == "w" else 4225)
                and all(map(isfinite, d[key])), key)
    for key, expected in [("x", rec["sample"]["array_f64le_c_sha256"]["truth"]),
                          ("w", rec["window_delta_B_um"]["f64le_c_sha256"])]:
        require(sha256(struct.pack(f"<{len(d[key])}d", *d[key])).hexdigest() == expected, key)
    for value, ref in zip(d["t"], detrend(d["x"])):
        close(value, ref)
    for key, label in (("ep", "plane"), ("ef", "full")):
        error = d[key]
        for val, ref in zip(error, detrend(error)):
            close(val, ref)
        h, diff = mse(error)
        close(h, rec["metrics"][label]["h"])
        close(diff, rec["metrics"][label]["d"])
    profile = rows("profile.csv")
    require(len(profile) == 65, "row length")
    for col, row in enumerate(profile):
        k = 28*65 + col
        close(float(row["east_m"]), (col-32)*1.5)
        close(float(row["south_m"]), -6)
        close(float(row["truth_m"]), d["t"][k])
        close(float(row["plane_m"]), d["t"][k]+d["ep"][k])
        close(float(row["full_m"]), d["t"][k]+d["ef"][k])
    for k, row in enumerate(rows("windows.csv")):
        close(float(row["east_m"]), (k % 61 - 30)*1.5)
        close(float(row["south_m"]), (k // 61 - 30)*1.5)
        close(float(row["delta_B_um"]), d["w"][k], 0)
    close(fsum(d["w"]), 1000 * rec["change_B_mm"], 1e-9)
    table = re.findall(r"<td>([^<]+)</td>", html)
    metrics = rec["metrics"]
    expected = []
    for key in ("h", "d", "b"):
        base, full = (metrics[label][key] for label in ("plane", "full"))
        if key == "b":
            expected.extend([f"{base*1000:.3f}", f"{full*1000:.3f}", f"{(full-base)*1000:.3f} mm"])
        else:
            expected.extend([f"{base:.5f}", f"{full:.5f}", f"{100*(full-base)/base:.2f}%"])
    expected.extend(f"{float(row[key]):.6f}" for row in profile
                    for key in ("truth_m", "plane_m", "full_m"))
    require(expected == [v.replace("−", "-") for v in table], "visible score or fallback table")
    print("OK: 4225 cells, 7434 pairs per method, 3721 contributions, 65 profile points, tables")


if __name__ == "__main__":
    verify()
