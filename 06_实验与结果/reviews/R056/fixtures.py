"""Only in-memory toy records and R041 synthetic regressions."""
from copy import deepcopy
import json
import unittest

from frozen import (IDS, PIN, SCHEMA, VIEWS, compare, encode, pending, portable,
                    require, sha, snapshot)
from receipts import inspect_fixture


def rebind(src,change):
    """Change the first synthetic binding and refresh all syntactic hashes."""
    fake = deepcopy(src)
    receipt = json.loads(fake.public("001.json"))
    change(receipt["binding"])
    receipt["signature"] = sha(encode(receipt["binding"]))
    raw = encode(receipt)
    fake.public_data["001.json"] = fake.local_data["001"]["receipt.json"] = raw
    manifest = json.loads(fake.public("prediction.json"))
    manifest["records"][0]["receipt_sha256"] = sha(raw)
    blob = fake.public_data["prediction.json"] = encode(manifest)
    return fake,sha(blob)


def local_tests(m):
    fixture = m.synthetic.Fixture(["ok","no_overlap","plane_support"])

    class Transition(unittest.TestCase):
        def test_pair_and_binding(self):
            old = ["M1112885551RC","M1112899753RC"]
            for k,v in [("schema","E014.image-only.1"),("pids",old),("pids",VIEWS[::-1]),
                        ("pids",[VIEWS[0].replace("RC","LC"),VIEWS[1]]),
                        ("shape",[129,128]),("diameter_m",5),("step_m",1.),
                        ("pressure_radii_m",[6,3]),("axes",["east","south"]),
                        ("masks",["common","common6","fixed"]),("reference_radius_m",1737401)]:
                bad,digest = rebind(fixture,lambda b:b.update({k:v}))
                with self.subTest(k=k),self.assertRaisesRegex(ValueError,"fixture 001"):
                    inspect_fixture(m,bad,bad.job,digest)

        def test_station_injection(self):
            for key,val in (("key","365"),("key","0010"),("frames",3),("orbit",1168),
                            ("site","1168-543-3"),("same_edges",0)):
                bad,digest = rebind(fixture,lambda b:b["position"].update({key:val}))
                with self.subTest(key=key),self.assertRaisesRegex(ValueError,"fixture 001"):
                    inspect_fixture(m,bad,bad.job,digest)

        def test_manifest_resealed(self):
            for key,value in [("schema","E014.image-only.1"),("freeze_sha256","9"*64),
                              ("gate",dict(summary_sha256="4"*64,prediction_sha256="5"*64))]:
                bad = deepcopy(fixture)
                obj = json.loads(bad.public("prediction.json"))
                obj["job"][key] = value
                ident = obj["job_sha256"] = sha(encode(obj["job"]))
                blob = bad.public_data["prediction.json"] = encode(obj)
                with self.subTest(key=key),self.assertRaises(ValueError):
                    inspect_fixture(m,bad,ident,sha(blob))

        def test_assets_and_modules_untrusted(self):
            for section in ("prediction","assets"):
                for key in m.synthetic.job()[section]:
                    job = m.synthetic.job()
                    job[section][key] = "0"*64
                    with self.subTest(key=key),self.assertRaises(ValueError):
                        m.identity.check_job(job,sha(encode(job)))

        def test_identity_export_and_extra_files(self):
            self.assertEqual(IDS[0],"001")
            self.assertEqual(IDS[-1],"364")
            self.assertEqual(len(m.identity.NAMES),365)
            self.assertEqual(m.identity.SCHEMA,SCHEMA)
            self.assertEqual(m.identity.VIEWS,["M1098408548RC","M1098422839RC"])
            for extra in ("365.json","437.json","000.json","004.json"):
                bad = deepcopy(fixture)
                bad.public_data[extra] = b"extra"
                with self.assertRaises(ValueError):
                    inspect_fixture(m,bad,bad.job,bad.expected)
            with self.assertRaises(ValueError):
                inspect_fixture(m,fixture,fixture.job,"0"*64)

        def test_max_window(self):
            np = m.identity.np
            keys = [f"13/{i//5+1}/{i%5+1}" for i in range(14)]
            spec = m.identity.specification(False,keys)
            self.assertEqual(spec["maps.npz"],{})
            arrays = dict(key=np.asarray(keys),axis_m=np.arange(-8,9)*.75,
                          disc_m=np.full((14,10,17,17),np.nan),full=np.zeros((14,17,17),bool))
            raw,ledger = m.synthetic.pack(arrays)
            m.identity.unpack(raw,ledger,spec["pressure.npz"])
            arrays["disc_m"] = arrays["disc_m"][:,:6].copy()
            raw,ledger = m.synthetic.pack(arrays)
            with self.assertRaises(ValueError):
                m.identity.unpack(raw,ledger,spec["pressure.npz"])

        def test_phase_gate(self):
            for function in (pending,m.witness.roster,m.witness.save_review):
                with self.assertRaises(PermissionError):
                    function()
            with self.assertRaises(ValueError):
                inspect_fixture(m,object(),fixture.job,fixture.expected)

    return unittest.defaultTestLoader.loadTestsFromTestCase(Transition)


def main():
    files = snapshot()
    with portable(files,tests=True) as m:
        old = unittest.defaultTestLoader.loadTestsFromModule(m.test_witness)
        new = local_tests(m)
        counts = (old.countTestCases(),new.countTestCases())
        require(counts==(23,7),"synthetic suite size")
        suite = unittest.TestSuite((old,new))
        result = unittest.TextTestRunner(verbosity=1).run(suite)
        require(result.wasSuccessful() and not result.skipped and result.testsRun==30,"regression failure")
        src = m.synthetic.Fixture(["ok","no_overlap","plane_support"]*4+["ok"])
        report = inspect_fixture(m,src,src.job,src.expected)
        require(report["phases"]==dict(mapped=5,initial=4,search=4) and
                report["totals"]==dict(frames=26,spots=65,same=52,cross=78,array_count=252,
                                        total_nodes=18785,valid_nodes=7225) and
                set(report["full_weight_exact"].values())=={"5/13"} and
                set(report["all_weight_exact"].values())=={"1"} and
                report["max_pressure_error_m"]<1e-11,"13 artificial tracks")
        compare("synthetic.json",dict(pins_sha256=PIN,old_tests=counts[0],new_tests=counts[1],
                                      artificial_tracks=report))


if __name__=="__main__":
    main()
