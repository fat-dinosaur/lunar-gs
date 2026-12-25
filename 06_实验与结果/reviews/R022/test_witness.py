"""内存造景。只从 --positions 读取已公开的位置清单，不调用正式读盘、保存或签收。"""
import argparse
from copy import deepcopy
import io
from pathlib import Path
import unittest
import warnings
import zipfile

import numpy as np

from aperture import clearance, footprint, supported
from decisions import decision, proxy
from domains import E, S, GRID, orientation
from identity import (DOMAINS, KEYS, METHODS, PIN, SOURCES, VIEWS, array_id, arrays, binding, check_job,
                      decode, digest, encode, ledger, roster, sha)
from witness import examine, reviewed
from identity import Sources, PUBLISH, STAGE
from unittest.mock import Mock

REVISION = "c"*40
POSITIONS = None


def job():
    assets = {"local/lalt_images/"+pid+".IMG": sha(pid.encode()) for pid in VIEWS}
    assets.update({f"local/orbit/fixture{i}.bsp": sha(str(i).encode()) for i in range(17)})
    return dict(assets=assets, prediction=dict.fromkeys(SOURCES, "a"*64) | PIN, freeze_sha256="b"*64)


def peak(h, score):
    return dict(height_m=h, bias_px=0., score=score)


def meta(lines, status="ok"):
    fine = [peak(0., 1.), peak(160., .5)]
    mode = dict(status="ok", refined=fine, coarse=fine, edge_m=1000., gap=.5, first_m=-1000., last_m=1000.,
                n_heights=125, n_evaluated=3125)
    if status == "no_competitor":
        mode.update(refined=fine[:1], gap=2.)
    signal = dict(n=129**2, p10=.05, p50=.1, p90=.2, spread=.2-.05)
    result = dict(line0=lines, finite=[2000000]*2, views=list(VIEWS),
                  strip_hashes=[sha(f"fake_{j}_{x}".encode()) for j, x in enumerate(lines)],
                  modes=dict(balanced=mode, intensity=mode), chosen=None, status=status,
                  estimands={}, native_support={}, h0_proxy=dict(category="other", views=[signal, signal]),
                  sparse=dict(status="no_match", comparison="unavailable"))
    if status != "no_competitor":
        result.update(chosen=fine[0], raw_challengers=fine[1:], refined_challengers=fine[1:], competitor_gap=.5)
    return result


def synthetic_map(hole=False):
    # 平面已知，有限窗口内双景亮度沿东西方向变化。最外圈互异邻居不足 16。
    interior = np.maximum(abs(E), abs(S)) < 96
    if hole:
        interior[48, 48] = False
    raw = np.zeros_like(E)
    if hole:
        raw[48, 48] = np.nan
    residual = np.where(interior, 0., np.nan)
    slopes = np.broadcast_to(np.array([[.2, .1], [-.2, -.1]])[:, None, None], (2, 97, 97, 2))
    a = dict(raw=raw, peak=np.ones_like(E), gap=np.ones_like(E), plane=np.zeros_like(E),
             plane_offset_es=np.zeros(3), images=np.stack([E, E]).astype("f4")*.001,
             residual_init_m=residual, slopes=slopes)
    active = interior & (np.maximum(abs(E), abs(S)) <= 92)
    cover = interior.astype(float)
    a["fixed"] = a["common"] = active
    for m in METHODS[1:]:
        a[m] = residual
        a[m+"_inside"] = interior
        if m != "stereo":
            a[m+"_valid"] = a[m+"_usable"] = active
            a[m+"_coverage"] = cover.astype("f4")
    return a


def analytic(mask, all_disks=False, native=False):
    # 独立预期值，常零曲面，各核的积分严格为零。
    radius = 0. if not mask[48, 48] else (96. if mask.all() else 94. if mask[1, 1] else 92.)
    ok = radius > 0
    row = dict(n=int(mask.sum()), clearance_m=radius, nominal40=ok, guard40=ok)
    if native:
        return row
    value = 0. if ok else None
    row.update(center_m=value, bound_min_m=value, bound_max_m=value, shifted40_m=[0.]*8 if ok else [])
    for d in (30, 40, 50):
        row[f"nominal{d}"] = row[f"guard{d}"] = ok
        row[f"d{d}_m"] = row[f"g{d}_m"] = value
    if all_disks:
        row["disks"] = [[0.]*17 for _ in range(3)] if ok else None
    return row


def mapped(result, a):
    n = int(a["fixed"].sum())
    counts = dict(common=n, fixed=n, stereo=int(np.isfinite(a["stereo"]).sum()))
    for m in METHODS:
        if m == "plane":
            mask = np.ones((97, 97), bool)
        else:
            mask = a[m+"_inside"]
            counts[m+"_inside"] = int(mask.sum())
            if m != "stereo":
                counts[m] = n
                mask = a["common"]
        result["native_support"][m] = analytic(mask, native=True)
    result["counts"] = counts
    result["estimands"] = {d: {m: analytic(a[d], d == "common") for m in METHODS} for d in DOMAINS}


def pack(data):
    buf = io.BytesIO()
    np.savez(buf, **data)
    return buf.getvalue()


class Memory:
    def __init__(self):
        self.rows = roster(POSITIONS)
        self.payload = {}
        self.zips = {}
        j = job()
        records = []
        for i, (key, (pos, lines)) in enumerate(zip(KEYS, self.rows), 1):
            status = "ok" if i < 3 else "plane_support" if i == 3 else "no_competitor"
            r = meta(lines, status)
            a = {}
            if status == "ok":
                a = synthetic_map(hole=i == 2)
                mapped(r, a)
            addr = binding(i, pos, sha(encode(j)))
            ids = {name: array_id(x) for name, x in a.items()}
            blob = encode(dict(key=key, signature=sha(encode(addr)), maps=ids, result=r))
            self.payload[key+".json"] = blob
            self.zips[key] = pack(a)
            records.append(dict(binding=addr, receipt_sha256=sha(blob), status=status,
                                masks={d: ids.get(d) for d in DOMAINS}))
        env = dict.fromkeys(("python", "platform", "numpy", "scipy", "torch"), "fixture")
        self.payload["prediction.json"] = encode(dict(job=j, environment=env, records=records))
        self.expected = sha(self.payload["prediction.json"])

    def index(self):
        return self.rows

    def sealed(self, name):
        return self.payload[name]

    def maps(self, key):
        return self.zips[key]

    def mutate(self, key, edit):
        # 连同上层摘要一起重封，用以检验语义层拦截。
        obj = decode(self.payload[key+".json"])
        ledger_data = decode(self.payload["prediction.json"])
        rec = ledger_data["records"][int(key)-1]
        a = arrays(self.zips[key], obj["maps"])
        edit(obj["result"], a)
        self.zips[key] = pack(a)
        obj["maps"] = {k: array_id(x) for k, x in a.items()}
        rec["masks"] = {m: obj["maps"].get(m) for m in DOMAINS}
        self.payload[key+".json"] = encode(obj)
        rec["receipt_sha256"] = sha(self.payload[key+".json"])
        self.payload["prediction.json"] = encode(ledger_data)
        self.expected = sha(self.payload["prediction.json"])


class Synthetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = Memory()

    def test_complete_memory(self):
        report = examine(self.base, self.base.expected, REVISION)
        self.assertNotIn("approved", report)
        self.assertEqual(len(report["reviews"]), 154)
        self.assertEqual(report["phase_counts"], dict(mapped=2, initial=1, search=151))
        self.assertEqual(report["mapped_without_guard40"], {"002": "no_nominal40"})
        self.assertEqual(report["array_count"], 64)
        self.assertEqual(len(report["failures"]), 152)
        self.assertEqual(report["reviews"][0]["counts"]["common"], 8649)
        self.assertEqual(report["reviews"][1]["counts"]["common"], 8648)
        self.assertEqual(decode(encode(report)), report)

    def test_published_positions(self):
        self.assertEqual(roster(POSITIONS.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")), self.base.rows)
        with self.assertRaises(ValueError):
            roster(POSITIONS+b" ")

    def test_sealed_copies(self):
        s = object.__new__(Sources)
        s.revision = REVISION
        blob = self.base.sealed("001.json")
        copies = {PUBLISH+"/001.json": blob, STAGE+"/out/sealed/001.json": blob,
                  STAGE+"/out/001/receipt.json": blob}
        s.disk = lambda name: copies[name]
        s.git = Mock(return_value=blob)
        self.assertEqual(s.sealed("001.json"), blob)
        s.git.assert_called_once_with("cat-file", "blob", REVISION+":"+PUBLISH+"/001.json")
        for path in copies:
            copies[path] = blob+b" "
            with self.assertRaises(ValueError):
                s.sealed("001.json")
            copies[path] = blob
        s.git.return_value = b""
        with self.assertRaises(ValueError):
            s.sealed("001.json")
        with self.assertRaises(ValueError):
            s.sealed("155.json")
        with self.assertRaises(ValueError):
            s.maps("../other")

    def test_review_preconditions(self):
        reviewed(b"same", b"same", sha(b"same"))
        with self.assertRaises(ValueError):
            reviewed(b"before", b"after", sha(b"after"))
        with self.assertRaises(ValueError):
            reviewed(b"same", b"same", sha(b"other"))

    def test_digest_order_role_and_type(self):
        raw = self.base.sealed("prediction.json")
        with self.assertRaises(ValueError):
            ledger(raw, "0"*64, REVISION, self.base.rows)
        with self.assertRaises(ValueError):
            digest("abcd", 40)
        for edit in (lambda r: r.reverse(), lambda r: r.pop(), lambda r: r.append(r[0]),
                     lambda r: r[0]["binding"].update(role="training"),
                     lambda r: r[0]["binding"]["methods"].reverse(),
                     lambda r: r[0]["binding"].update(sequence=True),
                     lambda r: r[0]["binding"]["position"].update(row=47475)):
            obj = decode(raw)
            edit(obj["records"])
            changed = encode(obj)
            with self.assertRaises(ValueError):
                ledger(changed, sha(changed), REVISION, self.base.rows)

    def test_job_and_json(self):
        with self.assertRaises(ValueError):
            decode(b'{"key":0,"key":1}')
        with self.assertRaises(ValueError):
            decode(b'{"n":NaN}')
        for group in ("assets", "prediction"):
            j = job()
            j[group]["local/orbit/../oops.csv"] = j[group].pop(next(iter(j[group])))
            with self.assertRaises(ValueError):
                check_job(j)

    def test_broken_receipt_and_maps(self):
        for key in ("001", "154"):
            x = deepcopy(self.base)
            x.payload[key+".json"] += b"\n"
            with self.assertRaisesRegex(ValueError, key):
                examine(x, x.expected, REVISION)
        x = deepcopy(self.base)
        x.zips["001"] = x.zips["002"]
        with self.assertRaisesRegex(ValueError, "001"):
            examine(x, x.expected, REVISION)

    def test_duplicate_npz(self):
        buf = io.BytesIO(self.base.maps("001"))
        ids = decode(self.base.sealed("001.json"))["maps"]
        with warnings.catch_warnings(), zipfile.ZipFile(buf, "a") as z:
            warnings.simplefilter("ignore", UserWarning)
            z.writestr("gs.npy", z.read("gs.npy"))
        with self.assertRaises(ValueError):
            arrays(buf.getvalue(), ids)

    def test_resealed_data(self):
        for edit in (lambda r, a: a.pop("prior"),
                     lambda r, a: a.update(joint=a["joint"].astype("f4")),
                     lambda r, a: a.update(gs=a["gs"]+3.),
                     lambda r, a: a.update(fixed=~a["fixed"]),
                     lambda r, a: a.update(stereo_inside=~a["stereo_inside"]),
                     lambda r, a: a.update(inverse_coverage=a["inverse_coverage"]*.5),
                     lambda r, a: r["counts"].update(common=3),
                     lambda r, a: r["native_support"]["plane"].update(n=0),
                     lambda r, a: r["estimands"]["fixed"]["gs"].update(guard40=False),
                     lambda r, a: r["estimands"]["common"]["joint"]["disks"][1].pop(),
                     lambda r, a: r["estimands"]["common"]["stereo"].update(g40_m=1.),
                     lambda r, a: r.update(competitor_gap=.2)):
            x = deepcopy(self.base)
            x.mutate("001", edit)
            with self.assertRaisesRegex(ValueError, "001"):
                examine(x, x.expected, REVISION)

    def test_failed_maps_and_missing_support(self):
        for key, edit in [("003", lambda r, a: a.update(plane=E)),
                          ("003", lambda r, a: r.update(counts={})),
                          ("002", lambda r, a: r["estimands"]["fixed"]["plane"].update(d40_m=0.))]:
            x = deepcopy(self.base)
            x.mutate(key, edit)
            with self.assertRaisesRegex(ValueError, key):
                examine(x, x.expected, REVISION)

    def test_selection_and_proxy(self):
        r = meta([20, 40])
        self.assertEqual(proxy(r, [20, 40]), "other")
        with self.assertRaises(ValueError):
            proxy(r, [20, 41])
        r.update(refined_challengers=[peak(64., .99)], competitor_gap=1.-.99)
        with self.assertRaises(ValueError):
            decision(r)
        r.update(chosen=None, status="local_competitor")
        self.assertEqual(decision(r), "search")
        r.update(refined_challengers=[None], competitor_gap=None, status="unresolved_competition")
        self.assertEqual(decision(r), "search")

    def test_geometry(self):
        q = GRID[None].astype(float)
        q[0, :, 11, 0] = 10.
        self.assertFalse(orientation(q)[0][:, 10:12].any())
        mask = np.ones((97, 97), bool)
        mask[48, 64] = False
        self.assertEqual(clearance(mask), 30)
        self.assertFalse(supported(30., 40))
        self.assertFalse(supported(80., 40, 50))
        self.assertEqual(clearance(~mask), 0)
        row = footprint(7.+.1*E-.3*S, np.ones_like(mask), True)
        self.assertAlmostEqual(row["bound_min_m"], 7.-70*np.sqrt(.1), places=9)
        for seq in row["disks"]:
            self.assertAlmostEqual(seq[0], 7.)
            self.assertAlmostEqual(seq[1], 8.)
            self.assertAlmostEqual(seq[3], 4.)
            self.assertAlmostEqual(seq[9], 12.)
            self.assertAlmostEqual(seq[11], -8.)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--positions", type=Path, required=True)
    POSITIONS = p.parse_args().positions.read_bytes()
    unittest.main(argv=["test_witness"], verbosity=2)
