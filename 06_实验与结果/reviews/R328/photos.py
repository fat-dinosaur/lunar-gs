"""R328 固定 6 件 T11 校正图，逐站释放，默认复查已存表。"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from block import cross, need, probe
from tables import HERE, archive, describe, packet, validate

EYES = ("left", "right")
LEVELS = ("all", "strong", "mid", "low")
KEYS = {"left", "right", "K", "baseline_m", "valid_left", "valid_right", "roi"}
SHAPE = (1216, 1936)


def inputs(root, station, info):
    roi = np.zeros(SHAPE, bool)
    roi[32:1184, 400:1904] = True
    result = {}
    for lamp in (30, 270):
        file = root / f"{station}_{lamp}.npz"
        need(not file.is_symlink(), "no file redirects")
        with file.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
            handle.seek(0)
            with np.load(handle, allow_pickle=False) as f:
                need(set(f.files) == KEYS and np.array_equal(f["roi"], roi), "T11 schema")
                for eye in EYES:
                    img = f[eye]
                    v = f["valid_"+eye]
                    need(img.shape == v.shape == SHAPE and img.dtype == np.uint16
                         and img.max() <= 4095 and v.dtype == bool, "rectified pixels")
                    # 若冻结分母受损，停止核实输入，不静默去掉整块。
                    need(v[32:1184, 416:1888].all(), "nonvalid planned support")
                    result[eye, lamp] = img
        info[file.name] = digest
    return result


def process(imgs, eye, station):
    rows, spectra = [], []
    for i in range(18):
        for j in range(23):
            y, x = 32+64*i, 416+64*j
            region = np.s_[y:y+64, x:x+64]
            a, b = (imgs[eye, lamp][region].astype(np.float64) for lamp in (30, 270))
            rec = probe(a, b)
            z = cross(a, b)
            rows.append(dict(station=station, eye=eye, i=i, j=j, **rec))
            spectra.append(z)
    return rows, np.stack(spectra)


def real(root, write):
    need(json.loads((HERE/"synthetic.json").read_text(encoding="utf-8"))["positive_pass"],
         "missing synthetic control")
    info = dict(inputs={}, stations={})
    cells, summary, models, validation, gains = [], [], [], [], []
    for s in "ABC":
        images = inputs(root, s, info["inputs"])
        bundle = {eye: process(images, eye, s) for eye in EYES}
        del images
        eye_pass = []
        audit = {}
        for eye in EYES:
            key = dict(station=s, eye=eye)
            rows, product = bundle[eye]
            other = bundle["right" if eye == "left" else "left"][0]
            cells.extend(rows)
            audit[eye] = dict(levels={}, zero_energy=(~np.any(abs(product) > 0, axis=2)).sum(0).tolist())
            for level in LEVELS:
                take = [r for r in rows if level == "all" or level == r["level"]]
                audit[eye]["levels"][level] = packet(take)
                for g in ("integer", "calc", "R", "X"):
                    summary.append(dict(**key, level=level, group=g, **describe(take, g)))
            for group in ("X", "R"):
                mod, tab, ok, vals = validate(rows, other, product, group)
                models.extend([dict(**key, **r) for r in mod if r["mode"] != "train"])
                validation.extend([dict(**key, **r) for r in tab])
                audit[eye][f"pass_{group}"] = ok
                if group == "X":
                    eye_pass.append(ok)
                    for k, cell in enumerate(rows):
                        delta = dict(**key, i=cell["i"], j=cell["j"])
                        for mode in ("cross", "other"):
                            for h, name in enumerate(("mag", "sig")):
                                a, b = vals[mode][k, h, 1:]
                                delta[f"{mode}_{name}"] = float(a) if np.isfinite(a) else None
                                delta[f"{mode}_{name}_vs_neg"] = float(b) if np.isfinite(b) else None
                        gains.append(delta)
            line = [r for r in summary if r["station"] == s and r["eye"] == eye
                    and r["level"] == "all" and r["group"] == "X"][0]
            print(s, eye, "X n, medians, p95, gate",
                  *(line[z] for z in ("n", "dx50", "dy50", "r50", "r95")), eye_pass[-1], flush=True)
        audit["station_pass"] = all(eye_pass)
        info["stations"][s] = audit
        del bundle, product, vals
    for name, rows in (("cells.csv", cells), ("summary.csv", summary), ("models.csv", models),
                       ("validation.csv", validation), ("gains.csv", gains), ("audit.json", info)):
        archive(name, rows, write)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="已授权的六件 T11 校正图目录")
    parser.add_argument("--emit", action="store_true", help="写入本目录派生表")
    opt = parser.parse_args()
    real(opt.inputs, opt.emit)
    print("R328 six pairs OK")
