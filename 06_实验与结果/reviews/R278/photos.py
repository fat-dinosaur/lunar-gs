"""Local-only POLAR 11 input, preview and signature utilities for R278."""
from hashlib import sha256
from pathlib import Path
import argparse
import json

import numpy as np

H, W = 1216, 1936
LIGHTS = (30, 270)
STATIONS = ("A", "B", "C")
HERE = Path(__file__).resolve().parent
PRIVATE = HERE.parents[2] / "local" / "r278" / "preview"


def digest_array(a):
    """SHA-256 of C-order payload. Dtype and shape locked in load_pair."""
    return sha256(a.tobytes(order="C")).hexdigest()


def load_pair(root, station, light):
    if station not in STATIONS or light not in LIGHTS:
        raise ValueError("outside R278")
    path = Path(root) / f"{station}_{light}.npz"
    with np.load(path, allow_pickle=False) as f:
        a, valid = f["left"], f["valid_left"]
    if (a.shape != (H, W) or valid.shape != (H, W)
            or a.dtype != np.dtype("<u2") or valid.dtype != np.bool_
            or a.max() > 4095):
        raise ValueError("expected a 12-bit left plate and its bool validity")
    return a, valid


def preview(a, path):
    """Unmasked, full-resolution monochrome. Axis marks outside the image."""
    from PIL import Image, ImageDraw, ImageFont

    lut = np.rint(255*np.log1p(np.arange(4096)/64)/np.log1p(4095/64)).astype("u1")
    w, h = W+96, H+64
    image = Image.new("L", (w, h), 30)
    image.paste(Image.fromarray(lut[a]), (48, 32))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=15)
    for x in range(0, W+1, 20):
        n = 10 if x % 100 == 0 else 4
        u = x+48
        draw.line((u, 32-n, u, 31), fill=255)
        draw.line((u, h-32, u, h-33+n), fill=255)
        if x % 100 == 0:
            for v in [10, h-12]:
                draw.text((u, v), str(x), 255, font=font, anchor="mm")
    for y in range(0, H+1, 20):
        n = 10 if y % 100 == 0 else 4
        v = y+32
        draw.line((48-n, v, 47, v), fill=255)
        draw.line((w-48, v, w-49+n, v), fill=255)
        if y % 100 == 0:
            for u in [19, w-19]:
                draw.text((u, v), str(y), 255, font=font, anchor="mm")
    with path.open("xb") as f:
        image.save(f, format="PNG")


def inventory(root, render=False):
    entries = {}
    if render:
        PRIVATE.mkdir(parents=True, exist_ok=True)
    for s in STATIONS:
        for light in LIGHTS:
            key = f"{s}_{light}"
            a, valid = load_pair(root, s, light)
            entries[key] = dict(left=digest_array(a), valid_left=digest_array(valid))
            if render:
                preview(a, PRIVATE / (key+".png"))
    return entries


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("--preview", action="store_true")
    args = p.parse_args()
    print(json.dumps(inventory(args.inputs, args.preview), indent=2))
