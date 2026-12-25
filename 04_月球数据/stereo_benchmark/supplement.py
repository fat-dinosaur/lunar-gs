"""Three JPG headers and payloads immediately preceding the validation cache spans."""
from inputs import CACHE, TARGETS, HERE, ranges, save
import json

INTERVALS = ((190952684, 191032273), (580424498, 580503287), (975010437, 975087942))


def raw(i, fetch=False, enroll=False):
    start, stop = INTERVALS[TARGETS.index(i)]
    pin = None if enroll else json.loads((HERE / "extra.json").read_text(encoding="utf-8"))[str(i)]
    old = ranges.CACHE
    try:
        ranges.CACHE = CACHE
        return start, ranges.block("dynamic", start, stop, pin, fetch)
    finally:
        ranges.CACHE = old


if __name__ == "__main__":
    first = not (HERE / "extra.json").exists()
    result = {str(i): ranges.digest(raw(i, True, first)[1]) for i in TARGETS}
    if first:
        save(CACHE / "extra.json", result)
    print("Verified supplemental ranges")
