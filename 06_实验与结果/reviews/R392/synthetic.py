"""R392 人工整链。运行根须不存在，唯有人工夹具使用临时目录。"""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"05_算法代码/ellipsoid_gs"))
import train80 as app
from train80 import c, u, tr, np, need, pack, write, read, arrays, load, sha
import verify80 as vr


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("invalid signal missed")


def scene(k):
    n = u.N
    cut = n+3
    j = np.arange(cut)
    xy = np.column_stack((430+(j % 95)*5., 8+(j//95 % 70)*5.))
    d = np.where(j < 6650, 190., 180.)
    xy[n:] = [[600., 128.], [882., 335.], [950., 333.]]
    d[n:] = [202., 48.5, 395.5]
    x = k.inverse(xy, d).astype("f4")
    field = dict(xyz=x, scale=(x[:, 2:]*[1.5, 1., .5]/k.fx).astype("f4"),
                 quat=np.tile([1, 0, 0, 0], (cut, 1)).astype("f4"),
                 alpha=np.full(cut, .65, "f4"), gray=np.full(cut, .4, "f4"),
                 id=np.arange(cut, dtype="i8")+100, parent=np.full(cut, -1, "i8"),
                 born=np.where(j < n, 120, 121).astype("i8"))
    field["scale"][:31, 0] = np.float32(np.exp(-1.5))
    field["alpha"][n:] = [.8, 1.e-5, .2]
    field["gray"][n:] = [.8, .0002, .9998]
    return {t: v[:n].copy() for t, v in field.items()}, field


def cpu(k, base, full):
    n = u.N
    rows = [dict(order=i-n, gain=1., alpha=float(full["alpha"][i]), gray=float(full["gray"][i]))
            for i in range(n, n+3)]
    u.check_field(k, base, full, rows)
    raw = dict(full, xyz=full["xyz"].copy())
    raw["xyz"][-2:, 2] = k.fx*k.base/np.array([48., 396.])
    reject(lambda: u.check_field(k, base, raw, rows))
    for t, index, value in (("born", -1, 122), ("parent", -1, 8), ("id", -1, 99999),
                            ("gray", 0, .6), ("scale", -1, 0.), ("alpha", -1, 0.)):
        bad = dict(full)
        bad[t] = full[t].copy()
        bad[t][index] = value
        reject(lambda: u.check_field(k, base, bad, rows))
    bad = dict(full)
    bad["scale"] = full["scale"].copy()
    bad["scale"][[0, -1]] = bad["scale"][[-1, 0]]
    need(u.mask_bounds(k, bad).any(1).sum() == 31, "fixture")
    reject(lambda: u.old_mask(k, base, bad))
    eq = {a: a for a in u.ROLES}
    for moved, count in ((23, 9), (0, 0), (4, 3)):
        if moved != 23:
            eq = {a: "guard" if moved and a == "guard" else "keep" for a in u.ROLES}
        mapping, orders = u.schedule(eq, moved)
        r = dict(mapping=mapping, orders=orders, guard_moves=moved, stopped=not moved,
                 steps=30, seed=62, equivalent=eq)
        vr.plan_check(r, eq, moved)
        need(sum(map(len, orders)) == count*8, "draw")
        if moved:
            r["orders"][0].remove("keepB")
            reject(lambda: vr.plan_check(r, eq, moved))


def gpu(root, k, base, full):
    import torch
    import train
    tr.torch, tr.train = torch, train
    gs = train.load_graphdeco()
    cams = train.cameras(k, gs)
    ctx = dict(rig=k, src=base, cam=cams, images=np.full((2, *c.SHAPE), .45, "f4"),
               ok=np.ones((2, *c.SHAPE), bool))
    ctx["ok"][0, :, :368] = False
    ctx["ok"][1, :, -368:] = False
    parent = train.Model(k, base)
    tr.write_views(root, "base", tr.render(parent, cams))
    (root/"ready").mkdir()
    for name, field in (("keep", base), ("guard", full)):
        folder = root/"cpu"/name
        folder.mkdir(parents=True)
        pack(folder/"state.npz", **field)
        res = app.init_one(ctx, root, name, tr.check_native(parent))
        need(res["physical"] == [31, 31, 31], "boundary")
    weights = vr.mass(root/"guard", "init", full, k)
    need((weights["radius"][-2] > 0).all() and (weights["direct"][1] == 0).all() and
         (weights["direct"][0] > 0).all(), "cutoff or colour")
    r = dict(variant="raw", files=u.files(root))
    write(root/"ready.json", r)
    sig = app.execute(ctx, root, r, 0, "guard")
    sub = root/"b0_guard"
    need(sig == sha(sub/"complete.json"), "completion")
    info = vr.verify_run(root, k, "b0_guard", "guard", r, load(sub/"complete.json"))
    t = arrays(sub/"trace.npz")
    need(t["a"][0, -2, 0] < -9 and t["a"][1, -2, 0] == -9, "optimizer clamp")
    print("synthetic pass", info["last_update_max"], info["decode_m"], flush=True)


if __name__ == "__main__":
    k = c.Rig(**vr.independent.CAM)
    base, full = scene(k)
    cpu(k, base, full)
    app.free(True)
    path = Path(sys.argv[1])
    need(path.name == "r392-lock" and path.parent.name == "E080" and not path.exists(), "new root")
    path.mkdir()
    try:
        with TemporaryDirectory(dir=path, prefix="synthetic-") as work:
            gpu(Path(work), k, base, full)
    finally:
        path.rmdir()
