"""Check public commitments and every key, without private cache or network access."""
import json
import unittest
from collections import defaultdict
from math import degrees

from nomination import HERE, ORBITS, contract, digest, table
from scan import LOCK
from proof import csv_bytes


def raw(name):
    return (HERE/name).read_bytes().replace(b"\r\n", b"\n")


class Public(unittest.TestCase):
    def test_pins_and_scope(self):
        self.assertEqual(digest(raw("metadata_lock.json")), LOCK)
        for name in ("metadata_lock.json", "scan_lock.json"):
            lock = json.loads(raw(name))
            self.assertEqual(tuple(lock["orbits"]), ORBITS)
            self.assertFalse(lock["score_authorized"])
            for file, sha in lock["output_sha256_lf"].items():
                self.assertEqual(digest(raw(file)), sha)
        self.assertEqual(lock["metadata_lock_sha256_lf"], LOCK)
        self.assertEqual((lock["mixed_segments_saved"], lock["raw_windows_saved"]), (0, 0))
        scans = table(raw("scans.csv"))
        reqs = table(raw("scan_requests.csv"))
        self.assertEqual(len(reqs), len(scans))
        self.assertEqual([int(r["orbit"]) for r in reqs], list(ORBITS))
        self.assertEqual(sum(int(x["charge"]) for x in reqs), 6429440)
        for a, b in zip(scans, reqs, strict=True):
            self.assertEqual(b["url"], a["label_url"][:-4]+".dat")
            self.assertEqual(b["status"], "206")
            self.assertEqual(b["failure"], "")
            self.assertEqual((a["byte_start"], a["byte_end"], a["scan_bytes"]),
                             (b["byte_start"], b["byte_end"], b["charge"]))
            self.assertTrue(not b["min_gap_ms"] or int(b["min_gap_ms"]) >= 1500)

    def test_all_keys_and_projection_digests(self):
        windows, source = contract()
        self.assertEqual(source["sources"], json.loads(raw("metadata_lock.json"))["sources"])
        pts = {"/".join(map(str,p.key)): p for w in windows for p in w.points}
        bounds = {r["window"]:r for r in table(raw("windows.csv"))}
        scans = {int(x["orbit"]):x for x in table(raw("scans.csv"))}
        self.assertEqual(list(bounds), [w.site for w in windows])
        marked, keys, projected = set(), set(), defaultdict(list)
        original = {w.site: w for w in windows}
        counts = defaultdict(int)
        for x in table(raw("matches.csv")):
            p = pts.pop(x["clock_key"])
            o, r, s, j = [int(x[k]) for k in ("orbit", "record", "spot", "record_in_window_0")]
            span, scan = bounds[p.site], scans[o]
            self.assertEqual((p.orbit, p.spot, p.site), (o, s, x["window"]))
            self.assertEqual(x["local_id"], f"{o}/{p.ordinal}/{s}")
            self.assertEqual(j, p.ordinal - original[p.site].first_ordinal)
            self.assertEqual(x["key"], f"{o}/{r}/{s}")
            self.assertNotIn(x["key"], keys)
            keys.add(x["key"])
            self.assertEqual(r, int(span["first_record"]) + j)
            self.assertEqual(int(x["flag_u32"]) & 0x4FF, 0)
            deg = degrees(int(x["off_u16"])/20000)
            self.assertTrue(0 <= deg <= 2 and abs(deg - p.off_deg) <= .000501)
            self.assertTrue(int(scan["scan_first_record"]) <= r <= int(scan["scan_last_record"]))
            counts[p.site] += 1
            marked.add((o, r))
            projected[o].append({k:x[k] for k in ("window","clock_key","record","flag_u32","off_u16")})
        self.assertEqual((len(pts), len(marked), len(keys)), (0, 1015, 3148))
        total = 0
        for w in windows:
            s = bounds[w.site]
            self.assertEqual(s["product"], scans[w.orbit]["product"])
            self.assertEqual(int(s["orbit"]), w.orbit)
            self.assertEqual(int(s["frames"]), w.count)
            self.assertEqual(int(s["spots"]), counts[w.site])
            a = int(s["first_record"])
            b = a + w.count - 1
            self.assertEqual((int(s["last_record"]), int(s["byte_start"]), int(s["byte_end"]),
                              int(s["nbytes"])), (b, (a-1)*256, b*256-1, w.count*256))
            for i in range(a, b+1):
                marked.remove((w.orbit, i))
            total += int(s["nbytes"])
        self.assertEqual((marked, total), (set(), 259840))
        for log in table(raw("scan_requests.csv")):
            rows = projected[int(log["orbit"])]
            rows.sort(key=lambda x: tuple(map(int, x["clock_key"].split("/"))))
            self.assertEqual(digest(csv_bytes(rows)), log["projected_sha256"])


if __name__ == "__main__":
    unittest.main()
