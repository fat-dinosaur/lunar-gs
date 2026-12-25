"""Offline review of the pending scope. No payload paths or authorization operations."""
from collections import Counter
import csv
from hashlib import sha256
import io
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lunokhod_delivery import prepare
from lunokhod_delivery.registry import digest


def pending(plan):
    """Cell j of the mask list corresponds to the j-th frame of this window."""
    result = io.StringIO()
    writer = csv.writer(result, lineterminator="\n")
    writer.writerow(["window_1", "site", "product_id", "record_first_1", "frames",
                     "spot_masks_hex", "radius_slots", "state"])
    for seq, w in enumerate(plan.windows, 1):
        masks = [0] * (w.size//256)
        for p in w.spots:
            masks[p.base//256] |= 1 << (p.spot-1)
        if not all(masks) or sum(mask.bit_count() for mask in masks) != len(w.spots):
            raise ValueError("unexpected frame coverage")
        writer.writerow([seq, w.spots[0].site, w.name.split(".")[0].upper()+"_DAT",
                         w.spots[0].key.split("/")[1], len(masks),
                         "|".join(f"0x{mask:02x}" for mask in masks), len(w.spots), "pending"])
    return result.getvalue()


if __name__ == "__main__":
    reader = prepare()
    expected = pending(reader.plan)
    if Path(__file__).with_name("requests.csv").read_text("ascii") != expected:
        raise SystemExit("public scope table differs")
    print("plan", digest(reader.plan))
    print("requests.csv (LF)", sha256(expected.encode("ascii")).hexdigest())
    print("windows", len(reader.plan.windows), "keys", len(reader.spots),
          "slots", sorted(Counter(p.spot for p in reader.spots).items()))
    print("edges", sorted(Counter(e.kind for e in reader.plan.edges).items()))
    print("No data release requested or authorized.")
