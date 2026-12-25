"""Offline replay with NPY/NPZ-only member guard and no allowed network access."""
from collections import Counter
import json
from zipfile import ZipFile
import metadata
from metadata import CACHE, HERE, save
import split
import posthoc


def check():
    original = ZipFile.open
    opener = metadata.urlopen
    counts = Counter()

    def guard(z, name, mode="r", pwd=None, *, force_zip64=False):
        label = name if isinstance(name, str) else name.filename
        if mode != "r":
            raise ValueError("non-read ZIP request")
        if label in ("intrinsics.npy", "cam2world.npy"):
            counts[label] += 1
        elif label.endswith(".npz"):
            counts["camera"] += 1
        else:
            raise ValueError("non-camera ZIP access denied")
        return original(z, name, mode, pwd, force_zip64=force_zip64)

    def reject(*args, **kwargs):
        raise ValueError("offline replay")

    try:
        ZipFile.open = guard
        metadata.urlopen = reject
        split.run(False, True)
        obj = posthoc.run()
        save(CACHE / "posthoc.json", obj)
        if (CACHE / "posthoc.json").read_text(encoding="utf-8") != (
                HERE / "posthoc.json").read_text(encoding="utf-8"):
            raise ValueError("changed post hoc diagnostic")
    finally:
        metadata.urlopen = opener
        ZipFile.open = original
    print("Replayed metadata and counterexamples", dict(counts))


if __name__ == "__main__":
    check()
