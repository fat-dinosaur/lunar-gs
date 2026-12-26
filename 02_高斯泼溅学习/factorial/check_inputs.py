"""Post-hoc diagnostic for a zero Q contrast. No optimization or scoring changes."""
import argparse
import csv
import json
import math
from pathlib import Path

from experiment import (BLOCKS, HERE, SEEDS, TERRAIN_PIN, WORLDS, array_id, check, digest,
                        frozen, np, write)
from solver import NOISE, gaussian_filter, guidance


def audit(repo):
    check()
    for file, pin in json.loads((HERE/"result.json").read_text(encoding="utf-8"))["files"].items():
        assert digest(HERE/file) == pin
    terrain = frozen(repo/"05_算法代码/src/lunargs/terrain.py", TERRAIN_PIN, "terrain_audit")
    rows = []
    for seed in SEEDS:
        with (HERE/f"cells{seed}.csv").open(encoding="utf-8", newline="") as f:
            original = list(csv.DictReader(f))
        for angle, diameter, light in BLOCKS:
            sim = terrain.Terrain.make(seed, diameter)
            data = []
            for kind in WORLDS:
                _, image = sim.observe(kind, (-angle, angle), noise_seed=(seed << 8)+diameter,
                                       sun_offsets_deg=((0, 0), (4, 8) if light else (0, 0)))
                data.append(image.astype("<f4"))
                raw = data[-1].astype(float)
                medians = np.median(raw, axis=(1, 2)).clip(.01)
                gains = np.sqrt(medians.prod())/medians
                on = raw*gains[:, None, None]
                power = [float(2*np.mean(gaussian_filter(y.mean(0), .7, order=(0, 1))**2))
                         for y in (raw, on)]
                (_, w0, a0), (_, w1, a1) = (guidance(raw, angle, g) for g in (np.ones(2), gains))
                np.testing.assert_allclose(np.maximum(power, .0005)*math.sin(math.radians(angle))**2,
                                           [a0, a1], atol=1.e-15)
                rows.append(dict(seed=seed, angle=angle, diameter_m=diameter, changed=light,
                                 world=kind, power_raw=power[0], power_corrected=power[1],
                                 equal_Q=int(a0 == a1), max_weight_shift=float(abs(w1-w0).max())))
            samples = [r for r in original if (int(r["angle"]), int(r["diameter_m"]),
                                               int(r["changed"])) == (angle, diameter, light)]
            assert len(samples) == 64 and {s["inputs"] for s in samples} == {array_id(*data)}
            if all(r["equal_Q"] for r in rows[-3:]):
                for r in samples:
                    if r["Q"] == "0":
                        match, = [s for s in samples if s["Q"] == "1" and all(
                            s[k] == r[k] for k in ("renderer", "T", "A", "H", "W", "step"))]
                        assert r["heights"] == match["heights"]
    write("inputs.csv", rows)
    print("matched images", len(rows), "equal Q", sum(r["equal_Q"] for r in rows),
          "max raw", max(r["power_raw"] for r in rows),
          "max corrected", max(r["power_corrected"] for r in rows),
          "max weight change", max(r["max_weight_shift"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=HERE.parents[1])
    audit(parser.parse_args().repo)
