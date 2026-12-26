"""Fabricated heights and pressure tables on the frozen public horizontal design."""
from collections.abc import Mapping

import numpy as np
from eimmart_image import contract as image
from eimmart_score.population import SIZES, design
from eimmart_score.synthetic import fixture, with_pressure
from .horizontal import KEYS, array_hash
from .inputs import SCHEMA


class Tables(Mapping):
    """Produce one entirely artificial station on demand."""
    def __init__(self, rows, *, drift=True):
        self.rows = rows
        self.drift = drift

    def __iter__(self):
        return iter(KEYS)

    def __len__(self):
        return len(KEYS)

    def __getitem__(self, key):
        if key not in KEYS:
            raise KeyError(key)
        r = self.rows[int(key)-1]
        axis = np.arange(-8, 9, dtype=float)*.75
        s = r["spots"]
        full = np.zeros((len(s), 17, 17), dtype=bool)
        z = np.full((len(s), 10, 17, 17), np.nan)
        for j, spot in enumerate(s):
            if spot["common"]["disc_full"]:
                full[j] = True
                z[j] = np.array(spot["common"]["disc_m"])[:, None, None]
                if self.drift:
                    z[j, 3] += .125*spot["spot"]*axis[None, :]
        return dict(key=np.array([spot["key"] for spot in s]), axis_m=axis, disc_m=z, full=full)


def made(full=True, drift=True):
    rows, records = fixture(full)
    with_pressure(rows)
    tables = Tables(rows, drift=drift)
    for site, r in zip(design()[0], rows, strict=True):
        p = r["binding"]["position"]
        p.update(lon_E=float(site["lon_e"]), lat_N=float(site["lat_n"]))
        b = image.binding(p, "1"*64)
        b["schema"] = SCHEMA
        r.update(binding=b, signature=image.sha(image.encode(b)),
                 projected_images_sha256="2"*64 if full else None)
        r["center"] = {d: dict(n=129**2 if full else 0, fraction=1. if full else 0.,
                               point_m=[0. if full else None]*n, disc_m=[0. if full else None]*n)
                       for d, n in SIZES.items()}
        ids = {k: array_hash(v) for k, v in tables[p["key"]].items()}
        r["files"] = {"pressure.npz": dict(sha256="3"*64, arrays=ids),
                      "maps.npz": dict(sha256="4"*64, arrays={})}
    return rows, records, tables
