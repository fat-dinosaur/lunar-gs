"""R403 人工反证，不加载封存实物。"""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"05_算法代码/ellipsoid_gs"))
import refine82_run as app
from refine82_run import io, np, api, need, torch, algorithm

K = api.Stereo(33, 33, 100., 100., 16., 16., .1, 17.)


def example(alpha=None, color=.5):
    uvz = [(0., 0., 10.), (4., 0., 5.), (5., 0., 5.), (0., 1., 5.), (1., 1., 5.)]
    if alpha is not None:
        uvz.append((1., 0., 4.))
    uvz = np.asarray(uvz)
    n = len(uvz)
    xyz = uvz.copy()
    xyz[:, :2] *= xyz[:, 2:]/100
    scale = np.tile([.67, .60, .28], (n, 1))*xyz[:, 2:]/100
    a, col = np.full(n, .9), np.full(n, .5)
    born = np.zeros(n, np.int64)
    if alpha is not None:
        scale[-1] = np.array([1., .35, .28])*.04
        a[-1], col[-1], born[-1] = alpha, color, 1
    return dict(xyz=xyz, scale=scale, alpha=a, gray=col, quat=np.tile([1., 0., 0., 0.], (n, 1)),
                id=np.arange(n), parent=np.full(n, -1), born=born)


def read(k, cams, field, mask):
    model = api.Model(k, field)
    state = model.export()
    return [io.reader.direct(state, cam, mask[i])[0] for i, cam in enumerate(cams)]


def describe(pair):
    out = []
    for frame in pair:
        z = frame["z"]
        out.append(dict(horizontal4=float(z[16, 20]-z[16, 16]),
                        vertical1=float(z[17, 16]-z[16, 16]),
                        mse=float(((frame["image"][14:20, 14:23]-.5)**2).mean())))
    return out


def support_test(k, cams):
    target = np.full((2, k.height, k.width), .5, np.float32)
    use = np.zeros_like(target, bool)
    use[:, 14:20, 14:23] = True
    y, mask = api.observations(k, target, use)
    initial = example(.65)
    prior = read(k, cams, example(), mask)
    pair = [read(k, cams, f, mask) for f in (initial, example(.95), example(.65, .900887615))]
    old, start, moved, color = [describe(p) for p in [prior, *pair]]
    need(all(m["mse"] < a["mse"] for m, a in zip(moved, start)), "photometry")
    for key in ("horizontal4", "vertical1"):
        need(moved[1][key] > 0 > start[1][key] and old[1][key] < start[1][key], "detail")
        need(color[1][key] == start[1][key], "appearance-only")
    refs = algorithm.references(prior, use)
    m = api.Model(k, initial)
    up = algorithm.Update(m, "mix", refs)
    with torch.no_grad():
        original = m.a[-1, 0].item()
    def reg():
        packed = m.render(cams[0], measure=True)[0]
        h = algorithm.leakage(m, cams[0], up.born)
        return sum(algorithm.moments(packed, h, refs[0])[:2])
    grad = torch.autograd.grad(reg(), m.a)[0][-1, 0].item()
    with torch.no_grad():
        vals = []
        for sign in (-1, 1):
            m.a[-1, 0] = original+sign*.01
            vals.append(reg().item())
        m.a[-1, 0] = original
    fd = (vals[1]-vals[0])/.02
    need(abs(grad-fd) <= .03*abs(fd)+.001, "gradient")
    for mode in ("freeze", "gray", "mean", "double", "mix"):
        m = api.Model(k, initial)
        raw = io.packed(m)
        step = algorithm.Update(m, mode, refs)
        for _ in range(3):
            step.step(cams, y, mask)
        changed = raw != io.packed(m)
        need(changed.any(), "inert update")
        if mode == "gray":
            need(not changed[:, :-1].any(), "geometry")
        else:
            need(not changed[:-1].any() and changed[-1, :3].any(), "locked")
    return dict(old=old, start=start, opacity=moved, color=color, grad=grad, finite_difference=fd)


def cancellation(k, cams):
    # 同一左像素，近补核 .25、旧核 .5、远补核 2/3。两补核实际权重各 .25。
    scene = example(.65)
    for t in scene:
        scene[t] = scene[t][:3].copy()
    scene["xyz"] = np.array([[0., 0., 2.], [0., 0., 3.], [0., 0., 4.]])
    scene["scale"][:] = .02
    scene["alpha"] = np.array([.25, .5, 2/3])
    scene["born"] = np.array([1, 0, 1])
    m = api.Model(k, scene)
    ref = tuple(torch.as_tensor([x], device="cuda") for x in (16, 16, 3.))
    p = m.render(cams[0], measure=True)[0]
    q = algorithm.leakage(m, cams[0], api.tensor(scene["born"]))
    a, b, _, _ = algorithm.moments(p, q, ref)
    need(a.item() < 1.e-7 and b.item() > 8, "cancellation")
    return dict(mean=a.item(), second=b.item(), actual_Z=float((p[2, 16, 16]/p[1, 16, 16]).item()),
                correct_if_target_was_3=True, wrong_if_target_was_2_m=1.)


def stress(gs, root):
    k = api.Stereo(2880, 432, 4161.221, 4161.221, 1445.077, 216.186, .176252, 1654.136)
    cams = k.cameras(gs)
    gray = np.full((2, k.height, k.width), 128, np.uint8)
    ids = np.arange(196608).reshape(384, 512)
    D = np.where(ids % 7 == 0, 482., 440.)
    scene = api.seed(k, (1184, 34, 1696, 418), D, gray[0], ids)
    scene["born"] = ((ids.ravel() % 4) != 0).astype(np.int64)
    scene["alpha"].fill(.96)
    use = np.zeros_like(gray, bool)
    use[0, 34:418, 1184:1696] = True
    use[1, 34:418, 18:1905] = True
    y, mask = api.observations(k, gray/255., use)
    folder = root/"group"
    folder.mkdir()
    m = api.Model(k, scene)
    io.snapshot(m, folder, "initial", cams, mask)
    old = {t: v[scene["born"] == 0] for t, v in scene.items()}
    prior = read(k, cams, old, mask)
    refs = algorithm.references(prior, use)
    for key in ("group", "mix"):
        path = root/("trial_"+key)
        app.run_one(root, path, key, k, cams, y, mask, refs, 2)
        need(np.load(path/"states.npy", mmap_mode="r").shape == (3, 196608, 12), "trace")
    return io.budget()


if __name__ == "__main__":
    io.check_free(True)
    gs = api.render41.load_graphdeco()
    cameras = K.cameras(gs)
    result = dict(counterexample=support_test(K, cameras), cancellation=cancellation(K, cameras))
    path = Path(sys.argv[1])
    need(path.name == "R403" and not path.exists(), "use empty target")
    path.mkdir()
    try:
        with TemporaryDirectory(dir=path) as d:
            result["dense"] = stress(gs, Path(d))
    finally:
        path.rmdir()
    if not (io.HOME/"synthetic.json").exists():
        io.save(io.HOME/"synthetic.json", result)
    print(result)
