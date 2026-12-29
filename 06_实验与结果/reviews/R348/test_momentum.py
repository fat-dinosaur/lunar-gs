"""R348 的独立 CPU 夹具。仿照 train65 的一步与 train_core 的谱系，不调用渲染器。"""
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.functional import normalize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fork67 as f

KEYS = ("p", "q", "s", "a", "c")
FROZEN = dict(C0S0=(), C0S1=(), REP=(), C1S0=("c",), C1S1=("c",),
              XYZ=("q", "s", "a", "c"), QSA=("p", "c"))


def model(meta):
    n = len(meta["id"])
    i = torch.arange(n, dtype=torch.float32)[:, None]
    m = SimpleNamespace(n=n, meta=meta, heat=torch.zeros(n, 2, 4), seen=torch.zeros(n, 2))
    m.p = torch.cat((i+40, i+8, i+109), 1)
    m.q = normalize(torch.cat((i+1, i+.25, 1-i, i*.3), 1), dim=1)
    m.s = torch.cat((i*.1-8, i*.1-5, i*.1-6), 1)
    m.a, m.c = i*.35-1, i*.51+.72
    m.params = tuple(getattr(m, k).requires_grad_() for k in KEYS)
    rates = (.035, .006, .018, .04, .035)
    m.opt = torch.optim.Adam([dict(params=[p], lr=r)
                              for p, r in zip(m.params, rates, strict=True)],
                             eps=1e-10, betas=(.9, .999), foreach=False)
    return m


def update(m, j, skip=()):
    """参照实作。参考解直接跳过指定参数的 Adam 更新与步后投影。"""
    m.opt.zero_grad(set_to_none=True)
    t = sum(p.mean(1) * (.03 + i * .01) for i, p in enumerate(m.params))
    photo = (t - .001*j).square().mean()
    photo.backward()
    reg = (.0025 * m.q[:, 0] * m.p[:, 0] + .001 * m.a[:, 0]).mean()
    # 与第 120 步一样，诊断时会查询所有叶张量，部分与此正则无关。
    diag = torch.autograd.grad(reg, m.params, retain_graph=True, allow_unused=True)
    reg.backward()
    for k in skip:
        getattr(m, k).grad = None
    m.opt.step()
    with torch.no_grad():
        if "q" not in skip:
            m.q.copy_(normalize(m.q, dim=1))
        for k, p, lo, hi in (("p", m.p[:, 2], 48, 396), ("s", m.s, -11, -1.5),
                             ("a", m.a, -9, 9), ("c", m.c, -9, 9)):
            if k not in skip:
                p.clamp_(lo, hi)
        m.heat[:, 0, :] += t[:, None]
        m.seen[:, 1] += 1
    return (float(photo.detach()), float(reg.detach()),
            tuple(float(g.norm()) if g is not None else None for g in diag))


def mid():
    # 让 ID 与行号分离。上次出生的核中，一个存活，一个再次分裂。
    m = model(dict(id=np.array([8, 41, 5, 11, 43, 2, 3, 45], np.int64),
                   born=np.array([0, 40, 0, 0, 40, 0, 0, 40], np.int64),
                   parent=np.array([-1, 6, -1, -1, 7, -1, -1, 9], np.int64)))
    for j in range(1, 61):
        update(m, j)
    return m


@torch.no_grad()
def split(m):
    # 人工重排。删 11，分裂 43 和 5，其他行保留。
    parents = [4, 4, 2, 2]
    keep = [6, 1, 7, 5, 0]
    source = keep + parents
    s = len(keep)
    meta = {k: v[source].copy() for k, v in m.meta.items()}
    meta["id"][s:] = np.arange(46, 50)
    meta["born"][s:] = 80
    meta["parent"][s:] = m.meta["id"][parents]
    z = model(meta)
    for p, q in zip(m.params, z.params, strict=True):
        q.copy_(p[source])
        src, dst = m.opt.state[p], z.opt.state[q]
        dst["step"] = src["step"].clone()
        for k in ("exp_avg", "exp_avg_sq"):
            dst[k] = torch.zeros_like(q)
            dst[k][:s].copy_(src[k][keep])
    z.p[s:, 0].add_(torch.tensor([-.1, .1, -.1, .1]))
    z.c[s:].copy_(torch.logit(z.c[s:].sigmoid()))
    return z


class TestFork(unittest.TestCase):
    def exact(self, x, y):
        self.assertEqual((x.dtype, x.shape, x.device), (y.dtype, y.shape, y.device))
        self.assertNotEqual(x.untyped_storage().data_ptr(), y.untyped_storage().data_ptr())
        self.assertEqual(x.detach().numpy().tobytes(), y.detach().numpy().tobytes())

    def same(self, x, y):
        self.assertEqual(x.n, y.n)
        self.assertIsNot(x.opt, y.opt)
        self.assertEqual(x.opt.state_dict()["param_groups"], y.opt.state_dict()["param_groups"])
        self.exact(x.heat, y.heat)
        self.exact(x.seen, y.seen)
        for k in ("id", "parent", "born"):
            self.assertFalse(np.shares_memory(x.meta[k], y.meta[k]))
            np.testing.assert_array_equal(x.meta[k], y.meta[k], strict=True)
        for i, k in enumerate(KEYS):
            p, q = getattr(x, k), getattr(y, k)
            self.assertIs(y.params[i], q)
            self.assertIs(y.opt.param_groups[i]["params"][0], q)
            self.assertTrue(q.requires_grad and q.is_leaf)
            self.exact(p, q)
            if p.grad is not None:
                self.exact(p.grad, q.grad)
            else:
                self.assertIsNone(q.grad)
            for name in ("step", "exp_avg", "exp_avg_sq"):
                self.exact(x.opt.state[p][name], y.opt.state[q][name])

    def test_discrimination(self):
        m = mid()
        # 错误做法的阳性对照。仅置零梯度，会吃到旧动量。
        c = m.c.detach().clone()
        m.opt.zero_grad(set_to_none=True)
        m.c.grad = torch.zeros_like(m.c)
        m.opt.step()
        self.assertFalse(torch.equal(c, m.c))
        self.assertEqual(m.opt.state[m.c]["step"].item(), 61)
        self.assertFalse(torch.equal(normalize(m.q, dim=1), m.q))

    def test_arms(self):
        m, seed = mid(), mid()
        self.assertEqual(set(f.ARMS), set(FROZEN))
        self.assertEqual(set(f.SECOND), {"C0S1", "C1S1", "REP"})
        for arm, skip in FROZEN.items():
            with self.subTest(arm=arm):
                self.assertCountEqual(f.locked(arm), skip)
                trial, ref = f.clone(m), mid()
                self.same(m, trial)
                for j in (61, 62):
                    self.assertEqual(f.advance_locked(trial, f.locked(arm), update, j),
                                     update(ref, j, skip))
                    self.same(ref, trial)
                    self.same(seed, m)
                    for k in KEYS:
                        q = getattr(trial, k)
                        self.assertEqual(torch.equal(q, getattr(seed, k)), k in skip)
                        self.assertEqual(trial.opt.state[q]["step"].item(), 60 if k in skip else j)
                # 确保撤销冻结时没有遗留的优化器钩子。
                update(trial, 63)
                update(ref, 63)
                self.same(ref, trial)

    def test_all_frozen_and_exception(self):
        m, ref = mid(), mid()
        zero = f.clone(m)
        self.assertEqual(f.advance_locked(m, KEYS, update, 61), update(ref, 61, KEYS))
        self.same(ref, m)
        f.check_locked(zero, m, KEYS, False)

        def fail(obj):
            with torch.no_grad():
                obj.c.add_(.125)
            raise RuntimeError("synthetic interruption")

        with self.assertRaisesRegex(RuntimeError, "synthetic interruption"):
            f.advance_locked(m, ("c",), fail)
        self.same(ref, m)
        update(m, 62)
        update(ref, 62)
        self.same(ref, m)
        with self.assertRaises(ValueError):
            f.check_locked(zero, m, ("c",), False)

    def test_topology(self):
        for arm in ("C0S1", "C1S1"):
            with self.subTest(arm=arm):
                skip = FROZEN[arm]
                start = mid()
                old = f.clone(start)
                for j in range(61, 81):
                    f.advance_locked(old, skip, update, j)
                new, ref = split(old), split(old)
                # 不用被测的 lineage 求答案。逐个查原 ID，再查父 ID。
                rows = dict(zip(old.meta["id"], old.c.detach(), strict=True))
                expected = torch.stack([rows[ident] if ident in rows else rows[pid]
                                        for ident, pid in zip(new.meta["id"], new.meta["parent"],
                                                              strict=True)])
                self.assertFalse(torch.equal(new.c, expected))
                if skip:
                    with self.assertRaises(ValueError):
                        f.check_transition(old, new, 80, skip)
                    with torch.no_grad():
                        ref.c.copy_(expected)
                f.inherit(old, new, 80, f.locked(arm))
                self.same(ref, new)
                f.check_transition(old, new, 80, skip)
                f.check_locked(start, new, skip, True)
                # 漏清一个新生核的矩也必须拒收。
                corrupt = f.clone(new)
                corrupt.opt.state[corrupt.p]["exp_avg"][-1, 1] = .25
                with self.assertRaises(ValueError):
                    f.check_transition(old, corrupt, 80, skip)
                f.advance_locked(new, skip, update, 81)
                update(ref, 81, skip)
                self.same(ref, new)
                f.check_locked(start, new, skip, True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    unittest.main(verbosity=2)
