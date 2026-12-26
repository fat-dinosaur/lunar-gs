"""No horizontal files, external assets, kernels, known results or owner releases."""
from copy import deepcopy
from itertools import combinations
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import predict_track as runner
import contract as c
import delivery
import observables as obs
import verify_public
import numpy as np


def artificial_job():
    return dict(schema=c.SCHEMA, freeze_sha256="1"*64, assets={}, environment={},
                eligibility=dict(common6=True, common=False),
                authorization=dict(id="E022", scope="image_run", approved=True, summary_sha256="2"*64,
                                   protocol_sha256=c.PROTOCOL_CANONICAL),
                gate=dict(summary_sha256="2"*64, prediction_sha256="3"*64),
                prediction={c.PROTOCOL: c.PROTOCOL_CANONICAL, "05_算法代码/aperture_image/contract.py": "4"*64,
                            "05_算法代码/aperture_pair/solver.py": "5"*64})


def sensor():
    p = {pid: dict(inside=True, sample=2500., line=400.) for pid in c.PIDS}
    return dict(line0=[200, 200], actual_line0=[200, 200], strip_sha256=["6"*64, "7"*64],
                zero_height=p, finite=[2000000, 2000000])


def plane():
    maps = {k: np.ones((129, 129), bool) if k in delivery.BOOL else np.zeros((129, 129))
            for k in delivery.MAPS}
    maps.update(slopes=np.zeros((2, 129, 129, 2)), plane_offset_es=np.zeros(3),
                images=np.zeros((2, 129, 129)))
    peak = dict(height_m=0., bias_px=0., score=.75)
    counts = {k: 129**2 for k in ("fixed", "common", "stereo", *delivery.UPDATES)}
    counts.update({k+"_inside": 129**2 for k in c.METHODS[1:6]})
    return (dict(status="ok", chosen=peak, modes=dict(balanced=dict(refined=[peak])),
                 counts=counts, sparse=dict(status="unavailable")), maps)


def refusal():
    return dict(status="no_overlap", chosen=None, sparse=dict(status="unavailable")), {}


def two_spots():
    keys = ["1/1/1", "1/1/2"]
    site = dict(key="001", site="synthetic", orbit=1, frames=1, lon_E=1., lat_N=0.,
                point_keys=keys, same_edges=1)
    pts = {k: (1, j+1, 1.+(-1)**j*.0005, 0.) for j, k in enumerate(keys)}
    return {"synthetic": site}, {"synthetic": pts}, {"synthetic": [(keys[0], keys[1], 0, 1)]}


def artificial_inventory():
    """Exactly 364/883/3374/5648 by construction. No catalogue query."""
    sites, edges, frame = [], {}, 0
    for i, key in enumerate(c.KEYS):
        keys, pairs, orbit = [], [], 1+i//28
        n = 3 if i < 155 else 2
        for _ in range(n):
            frame += 1
            ids = [f"{orbit}/{frame}/{j+1}" for j in range(5 if frame <= 536 else 2)]
            keys.extend(ids)
            pairs.extend(list(combinations(ids, 2))[int(frame <= 59):])
        sites.append(dict(key=key, site="fake-"+key, orbit=orbit, frames=n, lon_E=1., lat_N=0.,
                          point_keys=keys, same_edges=len(pairs)))
        edges[key] = [dict(key_a=a, key_b=b, inv_weight=1, bin15=0, baseline_m=25.) for a, b in pairs]
    return sites, edges


class Image(unittest.TestCase):
    def setUp(self):
        self.ledger = patch.object(obs, "catalog", return_value=two_spots())
        self.ledger.start()
        self.addCleanup(self.ledger.stop)
        self.addCleanup(obs.layout.cache_clear)

    def test_native_bounds_and_bindings(self):
        runner.validate_sensor(sensor())
        with self.assertRaises(ValueError):
            runner.validate_sensor(dict(sensor(), finite=[2000001, 1]))
        b = c.binding(obs.positions()[0], "a"*64)
        self.assertEqual((b["schema"], b["shape"], b["masks"], b["step_m"], b["diameter_m"]),
                         ("E022.image-only.1", [129, 129], ["common", "fixed", "common6"], 1.5, 5.))
        self.assertEqual(c.ARTIFICIAL, "E022.paired.synthetic.1")
        for change in (dict(schema="E020.image-only.1"), dict(authorization={}), dict(gate={}),
                       dict(prediction={"06_实验与结果/protocols/E020.json": "b"*64})):
            with self.assertRaises(ValueError):
                c.verify_job(dict(artificial_job(), **change))

    def test_success_refusal_and_pressure(self):
        station = obs.positions()[0]
        b = c.binding(station, "9"*64)
        for result, maps in (plane(), refusal()):
            with TemporaryDirectory(dir=c.HERE) as tmp:
                folder = Path(tmp)/station["key"]
                delivery.save_case(folder, b, sensor(), result, maps)
                row, raw = delivery.read_case(folder, b)
                arr = verify_public.pressure(tmp, row)
                self.assertEqual(arr["disc_m"].shape, (2, 10, 17, 17))
                self.assertEqual(int(arr["full"].sum()), 2*289 if maps else 0)
                self.assertEqual(len(row["same_edges"]), 1)
                self.assertEqual(len(row["spots"][0]["common6"]["disc_m"]), 6)
                if not maps:
                    self.assertTrue(np.isnan(arr["disc_m"]).all())
                self.assertEqual(raw, (folder/"receipt.json").read_bytes())
                (folder/"pressure.npz").write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    delivery.read_case(folder, b)

    def test_full_refusal_ledger(self):
        job = artificial_job()
        pin = c.sha(c.encode(job))
        with TemporaryDirectory(dir=c.HERE) as tmp:
            out = Path(tmp)
            sites, edges = artificial_inventory()
            template = out/"template"
            binding = c.binding(obs.positions()[0], pin)
            delivery.save_case(template, binding, sensor(), *refusal())
            rejected, _ = delivery.read_case(template, binding)
            case_root = out/"out"
            for site in sites:
                (case_root/site["key"]).mkdir(parents=True)

            def synthetic_read(folder, b):
                pos = b["position"]
                self.assertEqual(folder.name, pos["key"])
                spots = []
                for k in pos["point_keys"]:
                    _, r, s = map(int, k.split("/"))
                    spots.append(dict(rejected["spots"][0], key=k, record=r, spot=s))
                row = dict(rejected, spots=spots, same_edges=edges[pos["key"]],
                           binding=b, signature=c.sha(c.encode(b)))
                return row, c.encode(row)

            with patch.object(delivery, "read_case", side_effect=synthetic_read):
                seal = runner.issue(case_root, job, pin, sites)
            directory = case_root/"sealed"
            manifest, rows = c.read_seal(directory, seal)
            self.assertEqual(len(rows), 364)
            self.assertTrue(all(r["result"]["status"] == "no_overlap" for r in rows))
            changed = deepcopy(manifest)
            changed["job"]["schema"] = "E020.image-only.1"
            changed["job_sha256"] = c.sha(c.encode(changed["job"]))
            raw = c.encode(changed)
            (directory/"prediction.json").write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "wrong E022 job"):
                c.read_seal(directory, c.sha(raw))

    def test_solver_and_mechanical_scope(self):
        a = c.HERE.parent/"eimmart_image"
        for filename in ("delivery.py", "observables.py"):
            self.assertEqual((c.HERE/filename).read_bytes(), (a/filename).read_bytes().replace(b"E020", b"E022"))
        for args in ((0, 0), (1, 1)):
            self.assertRaises(ValueError, runner.assigned, *args)
        result, maps = plane()
        maps["common6"][0, 0] = False
        self.assertRaises(ValueError, delivery.audit, result, maps)


if __name__ == "__main__":
    unittest.main(verbosity=2)
