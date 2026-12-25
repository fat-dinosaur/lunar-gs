"""Read-only development checks for the paired-scene note. No training or test seeds."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import scipy
import torch

sys.dont_write_bytecode = True


def check_scene(root):
    path = root / "06_实验与结果/protocols/E000.json"
    cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    sys.path.insert(0, str(root / "05_算法代码/src"))
    from lunargs import scene, splat

    for file in (path, Path(scene.__file__), Path(splat.__file__)):
        print(file.name, hashlib.sha256(file.read_bytes()).hexdigest())
    print("numpy scipy torch", np.__version__, scipy.__version__, torch.__version__)
    if cfg["id"] != "E000" or cfg["roles"]["development"] != ["texture-3", "texture-9"]:
        raise ValueError("Review the protocol before running this check")
    errors = []
    print("seed diameter_m half_deg separation odd_energy_fraction")
    for seed in (3, 9):
        for diameter in cfg["diameter_m"]:
            patch = scene.Patch.make(cfg, seed, diameter)
            for angle in cfg["half_angles_deg"]:
                views = [-angle, angle]
                p, m, f = [patch.image_stack(kind, views) for kind in ("P", "M", "F")]
                flat_gap = max(np.max(abs(m[1] - m[0])), np.max(abs(f[1] - f[0])))
                gap0 = np.max(abs(p - m)) if angle == 0 else 0.0
                total = np.sum((p - m)**2)
                odd = 0.5 * np.sum((p[1] - p[0])**2)
                common = 2 * np.sum((p.mean(axis=0) - m[0])**2)
                errors.append((flat_gap, gap0, abs(total - odd - common)))
                if diameter == 8 and angle in (0, 4, 16):
                    fraction = f"{odd / total:.8f}" if total > 1e-20 else "NA"
                    print(seed, diameter, angle, f"{np.sqrt(total)/cfg['noise_sd']:.6g}", fraction)
    maxima = np.max(errors, axis=0)
    print("count, max(flat gap, nadir gap, energy residual)", len(errors), maxima)
    if not np.all(maxima < 1e-12):
        raise ArithmeticError("Scene symmetry or decomposition failed")

    # Matched-size diagnostic. Keep flat-image initialization except for z.
    # No clipping, additive noise, fitting, height extraction or evaluation seeds.
    print("seed half_deg RMS(P observed, M flat splats, F flat splats), projected M,F")
    with torch.no_grad():
        for seed in (3, 9):
            patch = scene.Patch.make(cfg, seed, 8)
            for angle in (4, 16):
                views = [-angle, angle]
                rms, residuals = [], []
                for kind in ("P", "M", "F"):
                    pair = patch.image_stack(kind, views)
                    if kind != "P":
                        images = torch.tensor(pair, dtype=torch.float32, device="cpu")
                        opt = splat._DEFAULTS
                        params, bg = splat._initialize(images, views, 11, opt)
                        params[0].zero_()
                        strips = list(splat._strips(patch.n, patch.n, opt.chunk_rows, images.device))
                        pair = np.stack([
                            torch.cat([splat._render(params, strip, a, background)
                                       for strip in strips]).numpy()
                            for a, background in zip(views, bg)
                        ])
                    diff = (pair[1] - pair[0])[8:-8, 8:-8].astype(np.float64)
                    rms.append(float(np.sqrt(np.mean(diff**2))))
                    residuals.append(diff)
                direction = residuals[0]
                projections = [float(np.vdot(direction, x) / np.vdot(direction, direction))
                               for x in residuals[1:]]
                print(seed, angle, rms, projections)

    # Two horizontal neighbours only. Same projected footprint at either sign.
    with torch.no_grad():
        z = torch.zeros((1, 2), dtype=torch.float32, device="cpu")
        strip = next(splat._strips(1, 2, 1, z.device))
        for gray in ([0.25, 0.75], [0.5, 0.5]):
            logits = torch.logit(z.new_tensor([gray]))
            peak_logits = torch.full_like(z, 0.85)
            for angle in (0.25, 4, 16):
                images = [
                    splat._render((z, logits, peak_logits), strip, a, 0.0)
                    for a in (-angle, angle)
                ]
                gap = (images[1] - images[0]).flatten()
                u, _, var = splat._project(z.new_tensor([-0.5, 0.5]), z.flatten(),
                                           angle, 0.5, strip.options)
                weights = 0.995 * peak_logits.sigmoid().flatten() * torch.exp(-0.5 * u**2 / var)
                expected = weights.prod() * (gray[1] - gray[0])
                torch.testing.assert_close(gap, expected.expand_as(gap), atol=2e-7, rtol=0)
                print("gray, half_deg, signed gaps", gray, angle, gap.tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Checkout containing the E000 protocol and lunargs")
    check_scene(parser.parse_args().root.resolve())
