"""Recreate the frozen primary tiles without SPICE or height search.

No image values are stored here. Only previously checked windows are read.
"""
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np

from freeze_gb import HERE, centres
from gb_context import PRIMARY, SECONDARY, TileRejected, dependencies, policy, raw_strip, site_for
from gb_tiles import _image


def _primary(records):
    return {k: {field: v for field, v in site.items()
                if field not in {"secondary", "diagnostic_status", "diagnostic_reason"}}
            for k, site in records.items()}


def _read_manifest():
    manifest = json.loads((HERE/"tiles.json").read_text(encoding="utf8"))
    data = manifest["sites"]
    if set(data) != {r["id"] for r in centres()}:
        raise ValueError("incomplete site list")
    first = json.dumps(_primary(data), ensure_ascii=False, allow_nan=False,
                       sort_keys=True, separators=(",", ":"))+"\n"
    if hashlib.sha256(first.encode()).hexdigest() != manifest["before_2010_sha256"]:
        raise ValueError("primary results differ from the pre-diagnostic batch")
    return data


class _Saved:
    def __init__(self, local, shared):
        policy()
        self.folder = Path(local).resolve()/"transfer"
        self.rectify = dependencies(Path(shared).resolve())[3]
        self.records = _read_manifest()
        self.img = {}

    def _record(self, lon, lat):
        if self.records is None:
            raise RuntimeError("closed reader")
        entry = self.records[site_for(lon, lat)["id"]]
        if entry["status"] != "ok":
            raise TileRejected(entry["status"], **entry.get("reason", entry["search"]))
        return entry

    def locate(self, lon_deg, lat_deg):
        return deepcopy(self._record(lon_deg, lat_deg)["search"])

    def read(self, lon_deg, lat_deg):
        return self._restore(lon_deg, lat_deg, "primary", PRIMARY)

    def read_2010(self, lon_deg, lat_deg):
        return self._restore(lon_deg, lat_deg, "secondary", SECONDARY)

    def _restore(self, lon, lat, group, ids):
        r = self._record(lon, lat)
        if group not in r:
            raise TileRejected(r["diagnostic_status"], **r.get("diagnostic_reason", {}))
        tile = r[group]
        model, diag = deepcopy(tile["model"]), deepcopy(tile["diag"])
        if tuple(model["pids"]) != ids or model["height_m"] != r["search"]["height_m"]:
            raise ValueError("inconsistent pair or height")
        pair = self.rectify.Pair.from_cameras(tile["b"], tile["A"])
        images = []
        for i, pid in enumerate(ids):
            source = diag["sources"][pid]
            if pid not in self.img:
                self.img[pid] = raw_strip(self.folder, pid)
            image, stats = _image(pair, i, self.img[pid], source["window_sl"], source["support_m"],
                                  pid, self.rectify)
            if stats["window_sha256"] != source["window_sha256"]:
                raise ValueError("window mismatch")
            images.append(image)
        images = np.stack(images)
        if hashlib.sha256(images).hexdigest() != tile["image_sha256"]:
            raise ValueError("pixel replay mismatch")
        diag["search"] = deepcopy(r["search"])
        return pair, images, model, diag


@contextmanager
def open_saved(local, *, shared=None):
    """Fast four-value read API for the successful sites only, no exact ray methods."""
    reader = _Saved(local, shared if shared else Path(local).resolve().parent)
    try:
        yield reader
    finally:
        reader.img.clear()
        reader.records = None
