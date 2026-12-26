"""Synthetic staged import of the real two solvers. No original assets or observation rows."""
import ast
from contextlib import chdir
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prediction_stage as p
import paired_gate
from test_gate import artificial_report
from test_stage import sandbox, put

PUBLIC = p.ROOT


def source(revision, name):
    # Before integration only the referenced, public protocol and decision source are needed.
    if (PUBLIC/name).is_file():
        return (PUBLIC/name).read_bytes()
    return subprocess.check_output(["git", "--no-lazy-fetch", "--no-replace-objects",
                                    "show", revision+":"+name], cwd=PUBLIC)


class Integration(unittest.TestCase):
    def test_pair_decision(self):
        raw = source("6662cdf", "05_算法代码/aperture_blind/gate.py")
        tree = ast.parse(raw)
        tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                     and node.name in ("tally", "decision")]
        order = tuple((group, str(i)) for group in "ab" for i in range(1, 6))
        ns = dict(s=SimpleNamespace(SCHEMA=p.ARTIFICIAL, GROUPS={"test": ("a", "b")},
                                    require=p.require, order=lambda split: order))
        exec(compile(tree, "aperture_blind/gate.py", "exec"), ns)
        for six, ten in ((9, 9), (9, 8), (8, 8)):
            pairs = [dict(group=g, key=key, old_dangerous=False, new_dangerous=False,
                          both_chosen=True, chosen_equal=True, status_equal=True, sparse_equal=False,
                          new_qualified=i >= 10-six, new_qualified10=i >= 10-ten,
                          common6_delta=int(i > 0), common_delta=int(i > 0)) for i, (g, key) in enumerate(order)]
            report = artificial_report(ten=ten >= 9)
            report.update(ns["decision"]("test", pairs))
            if six < 9:
                self.assertRaises(ValueError, paired_gate.verify, report, "1"*64)
            else:
                self.assertEqual(paired_gate.verify(report, "1"*64),
                                 dict(common6=True, common=ten >= 9))

    def test_packaged_engines(self):
        # Real public code, fake non-code inputs, fake history transport and no camera import.
        original = p.PINS
        with sandbox(ten=False) as f:
            for name in p.inventory():
                if name == p.PROTOCOL:
                    blob = source("e2068af", name)
                    self.assertEqual(p.sha(blob), "7efe2ffbcc5785b95712a94ae094f09c54fae246785adfd22ff5f6f7d707a02f")
                    p.contract.PROTOCOL_CANONICAL = put(f.root/name, blob)
                    f.lock["authorization"]["protocol_sha256"] = p.contract.PROTOCOL_CANONICAL
                    continue
                if not (name.endswith(".py") or name.startswith((p.ENGINE, "05_算法代码/eimmart_pair/"))):
                    continue
                blob = (PUBLIC/name).read_bytes()
                if name.endswith(".py"):
                    ast.parse(blob)
                for group in ("fixed", "engine"):
                    if name in original[group]:
                        self.assertEqual(p.sha(blob), original[group][name])
                        p.PINS[group][name] = p.sha(blob)
                put(f.root/name, blob)
            p.PINS_SHA = put(f.root/p.CODE/"whitelist.json", p.encode(p.PINS))
            # A synthetic whitelist must never point at the real assets.
            path = f.root/p.CODE/"prediction_stage.py"
            old = p.sha((PUBLIC/p.CODE/"whitelist.json").read_bytes()).encode()
            self.assertEqual(path.read_bytes().count(old), 1)
            put(path, path.read_bytes().replace(old, p.PINS_SHA.encode()))
            f.lock["prediction"] = p.source_list(f.root)
            frozen = put(f.root/p.LOCK, p.encode(f.lock))
            pin = p.stage(frozen, **f.sources)
            with patch.object(p, "ROOT", f.job), chdir(f.job):
                job = p.check_stage(pin, for_prediction=True)
            self.assertEqual(p.verify_release(job, pin, frozen), dict(common6=True, common=False))
            self.check_imports(f.job)

    def check_imports(self, root):
        # Import public code out of the staged copy; process isolation avoids stale modules.
        snippet = """
import sys
from pathlib import Path
from types import SimpleNamespace
root = Path.cwd()
alg = root/'05_算法代码'
sys.path[:0] = [str(alg/'aperture_stage'), str(alg)]
import prediction_stage as stage
job = stage.check_stage(sys.argv[1], for_prediction=True)
import aperture_pair as new
import eimmart_pair as old
import contract, delivery
assert stage.ROOT == root == new.ROOT == old.ROOT == contract.ROOT
assert Path(stage.snapshot_module().__file__).resolve() == alg/'eimmart_stage/history.py'
assert new.PIDS == contract.PIDS and new.METHODS == contract.METHODS
assert len(new.bindings.verify()['sha256_lf']) == 30
rt = SimpleNamespace(R=1737400., PIDS=old.PIDS, FRAME='MOON_ME_DE421')
a, b = [m.solver.Solver(rt, SimpleNamespace(check=lambda cams: None)).core for m in (old, new)]
assert a.volume.__globals__['cropped'] is a.cropped
assert b.volume.__globals__['cropped'] is not b.cropped
assert b.refine.__globals__['cropped'] is b.cropped
assert not any(k in sys.modules for k in ('spiceypy', 'eimmart_orbit.runtime', 'eimmart_stage.prediction_stage'))
assert not job['eligibility']['common']
"""
        subprocess.run([sys.executable, "-I", "-B", "-c", snippet, p.digest(root/"job.json")],
                       cwd=root, check=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
