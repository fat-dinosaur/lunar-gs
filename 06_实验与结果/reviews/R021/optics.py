"""Independent E006 input and truth reconstruction. No solver imports, no fitting."""
import argparse
import hashlib
from itertools import product
import json
from math import cos, sin, radians
from pathlib import Path

from phase1 import HERE, audit, check, digest, encode
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

SEAL_SHA = "9b20f633e81b574b2402da13231e582960c86085ee14a398bb293383112b2335"
SLOTS = list(product([8, 12], ["fixed", "changed"], "PMF"))
ORDER = (6, 2, 4, 9, 11, 0, 1, 7, 5, 10, 3, 8)
check(tuple(np.random.Generator(np.random.PCG64(181)).permutation(12)) == ORDER, "wrong order")
INDEX = {SLOTS[i]: j for j, i in enumerate(ORDER)}


def byte_id(x):
    header = json.dumps([list(x.shape), x.dtype.str], indent=2)+"\n"
    h = hashlib.sha256(header.encode("ascii"))
    h.update(x.tobytes(order="C"))
    return h.hexdigest()


def stream(seed, slot):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed, spawn_key=(slot,))))


def sun(elevation, azimuth):
    e, a = radians(elevation), radians(azimuth)
    return cos(e)*cos(a), cos(e)*sin(a), sin(e)


SUN = (sun(52, -27), sun(56, -19))


def incidence(dx, dy, light):
    a, b, c = light
    return (c-a*dx-b*dy)/np.sqrt(1+dx*dx+dy*dy)


class Field:
    """One background, two crater scales, three geometrical ray surfaces per view."""

    def __init__(self, seed):
        self.seed = seed
        wave, rock, pit = [stream(seed, i) for i in range(3)]
        scales = np.geomspace(1.6, 26, 10)
        k = 2*np.pi/scales
        powers = scales**wave.uniform(.70, .95)
        powers *= .18/(k*powers).sum()
        angle, phase = wave.uniform(0., 2*np.pi, (2, 10))
        self.waves = tuple(zip(powers, phase, k*np.cos(angle), k*np.sin(angle)))
        self.shift = rock.uniform(0., 2.5, 2)
        self.rocks = rock.uniform(.8, 1.7, (2, 64, 64))
        self.rad = rock.uniform(.32, .8, (64, 64))
        self.scale = rock.uniform(.05, .12, (64, 64))*(rock.random((64, 64)) < .35)
        self.cx, self.cy = pit.uniform(-1.6, 1.6, 2)
        self.depth = pit.uniform(.065, .10)
        self.inner, self.width = pit.uniform(.03, .14), pit.uniform(.28, .48)
        self.rim, self.skew = pit.uniform(.055, .12), pit.uniform(.30, .60)
        stretch = pit.uniform(1.025, 1.10)
        angle = pit.uniform(0., 2*np.pi)
        c, s = cos(angle), sin(angle)
        self.matrix = np.array([[c/stretch, s/stretch], [-s*stretch, c*stretch]])

    def surface(self, x, y, diameter=0):
        ix, u = np.divmod(x+self.shift[0], 2.5)
        iy, v = np.divmod(y+self.shift[1], 2.5)
        ij = iy.astype(int) % 64, ix.astype(int) % 64
        u -= self.rocks[0][ij]
        v -= self.rocks[1][ij]
        r, t = self.rad[ij], self.scale[ij]
        a = np.clip(1-(u*u+v*v)/r**2, 0., None)
        z = t*r*a**3
        slope = -6*t*a**2/r
        gx, gy = slope*u, slope*v
        for amplitude, phase, kx, ky in self.waves:
            theta = kx*x+ky*y+phase
            z += amplitude*np.cos(theta)
            g = -amplitude*np.sin(theta)
            gx += g*kx
            gy += g*ky
        if diameter:
            dz, dx, dy = self.pit(x, y, diameter)
            z += dz
            gx += dx
            gy += dy
        return z, gx, gy

    def pit(self, x, y, diameter):
        (a, b), (c, d) = self.matrix*(2/diameter)
        x, y = x-self.cx, y-self.cy
        u, v = a*x+b*y, c*x+d*y
        r = np.hypot(u, v)
        inside = np.clip((r-self.inner)/(1-self.inner), 0., 1.)
        outside = np.clip((r-1)/self.width, 0., 1.)
        w = inside*inside*(3-2*inside)
        flap = 1-outside*outside*(3-2*outside)
        lip = self.rim*(1+self.skew*u)
        depth = diameter*self.depth
        dz = depth*(w-1+lip*w*flap)
        radial = (6*inside*(1-inside)/(1-self.inner)*(1+lip*flap)
                  - lip*w*(6*outside*(1-outside))/self.width)
        grad = np.divide(radial, r, out=np.zeros_like(r), where=r != 0)
        gu, gv = grad*u+self.rim*self.skew*w*flap, grad*v
        return dz, depth*(gu*a+gv*c), depth*(gu*b+gv*d)

    def truth(self, diameter):
        # Grid of physical sample centres. Class M and F share a surface.
        axis = np.arange(-15.75, 16., .5)
        x, y = np.meshgrid(axis, axis)
        base = self.surface(x, y)[0]
        z = base+self.pit(x, y, diameter)[0]
        radius2 = (x-self.cx)**2+(y-self.cy)**2
        ring = (radius2 >= (.43*diameter)**2) & (radius2 <= (.55*diameter)**2)
        floor = radius2 <= (.125*diameter)**2
        check(ring.any() and floor.any() and not (ring & floor).any(), "mask shape")
        check((ring | floor).sum() == (ring | floor)[8:56, 8:56].sum(), "mask outside ROI")
        return {"P": z, "M": base, "F": base}, (ring, floor)

    def rays(self, uv, angle, diameter):
        u, y = uv
        c, s = cos(radians(angle)), sin(radians(angle))
        x = u/c
        for _ in range(7):
            h, gx, gy = self.surface(x, y, diameter)
            err = c*x-s*h-u
            if np.max(np.abs(err)) <= 1.e-11:
                return x, gx, gy
            x -= err/(c-s*gx)
        raise ValueError("ray intersection outside expected convergence")

    def images(self, angle):
        # F and M use the same ray. Both lights use the same ray and
        # albedo. The first exposure is identical across illumination cases.
        texture = stream(self.seed, 3)
        maps = [np.tanh(1.6*texture.standard_normal((m, m))) for m in (256, 96)]
        axis = (np.arange(192)-95.5)*(.5/3)
        u, y = np.meshgrid(axis, axis)
        out = np.empty((12, 2, 64, 64), dtype="<f4")
        noise = {d: stream((self.seed << 8)+d, 4).normal(0., .015, (2, 64, 64)) for d in (8, 12)}

        def detector(signal):
            box = signal.reshape(64, 3, 64, 3).mean(axis=(1, 3))
            return gaussian_filter(box, .65, mode="reflect")

        for camera, theta in enumerate((-angle, angle)):
            for hole in (0, 8, 12):
                x, gx, gy = self.rays((u, y), theta, hole)
                samples = [map_coordinates(grid, (y/step, x/step), order=3, prefilter=False,
                                           mode="grid-wrap") for grid, step in zip(maps, (.5, 1.5))]
                white = .335+.105*(.75*samples[0]+.25*samples[1])
                default = incidence(gx, gy, SUN[0])
                varying = incidence(gx, gy, SUN[1]) if camera else default
                for d in ([hole] if hole else [8, 12]):
                    for kind in ("P" if hole else "FM"):
                        if kind == "M":
                            _, du, dv = self.pit(x, y, d)
                            first = white*incidence(gx+du, gy+dv, SUN[0])
                            second = first*(varying/default)
                        else:
                            first, second = white*default, white*varying
                        plain = detector(first)
                        altered = detector(second) if camera else plain
                        for label, image in (("fixed", plain), ("changed", altered)):
                            out[INDEX[d, label, kind], camera] = np.clip(image+noise[d][camera], 0., 1.)
        return out


def regenerate(root):
    seals = root/"06_实验与结果"/"records"/"E006"/"sealed.json"
    check(digest(seals.read_bytes()) == SEAL_SHA, "unknown seal")
    table = audit.read_strict(seals)["bundles"]
    matches, keys = [], []
    for seed in audit.roster("evaluation"):
        field = Field(seed)
        for angle in (4, 16):
            key = f"s{seed}_a{angle}"
            img = field.images(angle)
            sha = byte_id(img)
            check(sha == table[key]["images"], f"input image digest differs for {key}: {sha}")
            keys.append(key)
            matches.append(sha)
        if len(keys) % 32 == 0:
            print("Image hashes verified", len(keys), flush=True)
    check(set(keys) == set(table), "registry key mismatch")
    return dict(seal_sha256=SEAL_SHA, bundles=len(keys), pairs=12*len(keys),
                ordered_input_hashes_sha256=digest(encode(list(zip(keys, matches)))),
                slot_order=[SLOTS[i] for i in ORDER])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    data = encode(regenerate(args.root))
    out = HERE/"images.json"
    if args.write:
        out.write_bytes(data)
    else:
        check(data == out.read_bytes(), "regeneration report mismatch")
    print(data.decode())
