"""Deterministic blind candidate queue. CLI only inspects ZIP directories, never images."""
from collections import defaultdict
import json
from zipfile import ZipFile

from inputs import CACHE, HERE, cap, np, ranges, save, separated


def priority(label):
    return ranges.digest(("StereoLunar-v2-holdout-01/"+label).encode("utf-8"))


def queue():
    exposed = json.loads((HERE / "exposed.json").read_text(encoding="utf-8"))["exposed"]
    manifests = json.loads(ranges.MANIFEST.read_text(encoding="utf-8"))
    candidates, used = {}, set()
    for name, (size, n, h) in ranges.ARCHIVES.items():
        tail = ranges.block(name, size-n, size, h, False, True)
        groups = defaultdict(list)
        with ZipFile(ranges.Sparse(name, tail)) as z:
            for i in range(0, manifests[name]["views"], 2):
                crc = tuple(z.getinfo(ranges.member(name, i+j, ext)).CRC
                            for j in (0, 1) for ext in ("npz", "exr"))
                groups[crc].append(i)
                if f"{name}/{i:05d}" in exposed:
                    used.update(crc)
        for crc, ids in groups.items():
            if len(ids) == 3:
                candidates[f"{name}/{ids[0]:05d}"] = (ids, crc)
    # A CRC collision can exclude a valid candidate, never sufficient to accept one.
    for label in sorted(candidates, key=priority):
        indices, crc = candidates[label]
        if not used.intersection(crc):
            yield label, indices


class Reserve:
    """Supply six meta-only Camera objects for each candidate, in queue order."""

    def __init__(self, exposures):
        self.seen = {p for item in exposures for p in item["poses"]}
        self.caps = [c for item in exposures for c in item["caps"]]
        self.accepted = []

    def consider(self, label, cameras):
        if len(self.accepted) >= 12:
            return "closed"
        if len(cameras) != 6:
            return "incomplete"
        keys = [a.identity() for a in cameras]
        if keys != keys[:2]*3 or keys[0] == keys[1]:
            return "bad_replicates"
        if self.seen.intersection(keys):
            return "reused_pose"
        if any(not np.array_equal(a.K, b.K) for a, b in zip(cameras, cameras[2:])):
            return "changed_intrinsics"
        pair = [cap(a) for a in cameras[:2]]
        if not separated(pair, self.caps, 2000.):
            return "insufficient_separation"
        self.seen.update(keys)
        self.caps.extend(pair)
        self.accepted.append(label)
        return "accepted_camera_only"


if __name__ == "__main__":
    items = list(queue())
    data = "\n".join(f"{label} {','.join(map(str, ids))}" for label, ids in items).encode()
    save(CACHE / "queue.json", dict(labels=len(items), sha256=ranges.digest(data),
                                    sensor_reads=0, reserved=0))
    print(len(items), ranges.digest(data))
