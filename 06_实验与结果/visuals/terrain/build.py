"""Assemble one portable, self-contained E027 figure from the published replay."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "E027-0658.html"
sys.path.insert(0, str(HERE.parent))
import source27 as src
import numpy as np


def checked_payload():
    """Keep the original grid. No fitting or resampling in the viewer."""
    rec, _, x, err, windows, lines, archive = src.collect()
    for name, raw in archive.items():
        src.check(raw == (src.HERE / name).read_bytes(), f"source27: {name} differs")
    grid, sample = rec["grid"], rec["sample"]
    src.check((sample["case"], sample["group"], sample["family"], sample["regime"])
              == ("0658", 31, "crater", "middle"), "different example")
    src.check(grid == dict(step_m=1.5, origin_ij=[32, 32], row_axis="S", col_axis="E",
                           profile_row=28, south_m=-6.0, zoom_cols=[24, 40]), "geometry")
    src.check((x.shape, err.shape, windows.shape) == ((65, 65), (2, 65, 65), (61, 61)),
              "array shapes")
    # D is the original whole-frame detrending operator. By linearity
    # D(p) = D(x) + D(p-x), and similarly for f. Check the full published row.
    t = src.detrend(x)
    h = np.stack([t, t + err[0], t + err[1]])
    np.testing.assert_allclose(h[:, grid["profile_row"]], lines, atol=1e-14, rtol=0)
    src.check(h.min() >= -4.5 and h.max() <= 1.5 and abs(err).max() <= 1.8
              and abs(err[1] - err[0]).max() <= .09 and abs(windows).max() <= 3,
              "fixed colour scale would clip")
    payload = dict(meta=rec, indexSha256=src.digest(archive["source.json"]))
    for name, a in zip(("x", "t", "ep", "ef", "w"), (x, t, *err, windows), strict=True):
        src.check(np.isfinite(a).all(), f"non-finite {name}")
        payload[name] = a.ravel(order="C").tolist()
    return payload, lines


def print_profile(lines):
    """Read-only fallback at the published section if JS or Canvas is unavailable."""
    rows = []
    for east, points in zip(src.COORD, lines.T, strict=True):
        numbers = "".join(f"<td>{v:.6f}</td>" for v in points)
        rows.append(f'<tr><th scope="row">{east:g}</th>{numbers}</tr>')
    return "\n".join(rows)


def render():
    data, lines = checked_payload()
    template = (HERE / "page.html.in").read_text(encoding="utf8")
    parts = {
        "STYLES": (HERE / "figure.css").read_text(encoding="utf8").rstrip(),
        "SCRIPT": (HERE / "figure.js").read_text(encoding="utf8").rstrip(),
        "ROWS": print_profile(lines),
        "DATA": json.dumps(data, allow_nan=False, ensure_ascii=False,
                           separators=(",", ":")).replace("<", "\\u003c"),
    }
    for name, value in parts.items():
        tag = "@@" + name + "@@"
        src.check(template.count(tag) == 1, f"missing or duplicate {tag}")
        template = template.replace(tag, value)
    return template.encode("utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="replay and verify without writing")
    args = parser.parse_args()
    body = render()
    if args.check:
        src.check(OUTPUT.read_bytes() == body, "HTML differs from replay")
    else:
        OUTPUT.write_bytes(body)
    print(OUTPUT.name, len(body), "bytes", sha256(body).hexdigest())


if __name__ == "__main__":
    main()
