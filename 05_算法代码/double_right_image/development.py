"""Replay the one authorized synthetic development receipt. No real image adapter calls."""
from pathlib import Path
import sys
import json
import tempfile

import numpy as np

import contract as c
import delivery
import sensor
from predict_track import offline
from observables import positions

sys.addaudithook(offline)
sys.path.insert(0, str(c.HERE.parent))
import double_right as model
from double_right.dev_case import IMAGE_SHA, inputs

SAMPLE = c.HERE/"development_receipt.json"


def run(path):
    lon, lat, strips = inputs()
    station, = [r for r in positions() if r["lon_E"] == lon and r["lat_N"] == lat]
    b = c.binding(station, IMAGE_SHA, "development")
    with model.rt.pair(shared=model.ROOT, solution="grail", timing="pds3", bus="v02") as cams:
        sensor_info = sensor.describe(cams, model, station, strips)
        result, maps = model.solve_pair(cams, lon, lat, strips)
        result = model.independent_route(cams, lon, lat, strips, result)
        previous = json.loads((c.HERE.parent/"double_right/development_prediction.json").read_bytes())
        c.require(delivery.array_ids(maps) == previous["arrays"] and previous["result"] == result,
                  "does not match authorized development prediction")
        delivery.save_case(path/"dev", b, sensor_info, result, maps)
        r, payload = delivery.read_case(path/"dev", b)
        if SAMPLE.exists():
            c.require(SAMPLE.read_bytes().replace(b"\r\n", b"\n") == payload, "changed receipt")
        else:
            c.write(SAMPLE, payload)
        print("development", len(payload), "bytes", c.sha(payload), flush=True)
        blank = tuple(model.Strip(np.full_like(x.data, np.nan), x.top) for x in strips)
        meta = sensor.describe(cams, model, station, blank)
        failed, empty = model.solve_pair(cams, lon, lat, blank)
        failed = model.independent_route(cams, lon, lat, blank, failed)
        c.require(not empty and failed["status"] != "ok", "blank accepted")
        b = c.binding(station, c.sha(b"blank"), "blank")
        delivery.save_case(path/"blank", b, meta, failed, empty)
        record, raw = delivery.read_case(path/"blank", b)
        c.require(all(x["common"]["disc_m"] == [None]*6 for x in record["spots"]),
                  "blank delivered heights")
        print("blank", failed["status"], failed["sparse"]["status"], c.sha(raw))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=c.HERE) as d:
        run(Path(d))
