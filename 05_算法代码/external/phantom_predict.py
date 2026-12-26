"""Prediction-only artificial acquisition adapter. Accept exactly the three sealed images."""
import argparse
import time

from model import solve_pair, orbit
from storage import BASE, ROOT, array_hash, encoded, save, sha, store_case
from strips import artificial
from witness import independent_route

KEYS = ("1", "2", "3")
DEV = ROOT / "local/lalt_sim/dev"


def predict(split, name, *, solver=solve_pair):
    src = DEV if split == "dev" else BASE / "anonymous"
    out = BASE/split/name
    records = []
    with orbit.pair() as cams:
        for key in KEYS:
            t0 = time.perf_counter()
            lon, lat, imgs = artificial(src/key/"image.npz")
            binding = dict(split=split, key=key, lon=lon, lat=lat, row=[st.top for st in imgs],
                           images=[array_hash(st.data) for st in imgs])
            meta, maps = solver(cams, lon, lat, imgs)
            meta = independent_route(cams, lon, lat, imgs, meta)
            signature = sha(encoded(binding))
            receipt = store_case(out, key, signature, meta, maps)
            records.append(dict(binding=binding, signature=signature, sha256=sha(encoded(receipt))))
            print(key, round(time.perf_counter()-t0, 2), "written", flush=True)
    save(out/"prediction.json", encoded(records))
    print("Prediction digest", sha(encoded(records)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["dev", "test"])
    parser.add_argument("--name", choices=["paired", "replay"], default="paired")
    opts = parser.parse_args()
    predict(opts.split, opts.name)
