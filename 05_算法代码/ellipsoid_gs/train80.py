"""E080 / R392. Serial DGR ingress, ordered restarts, and post-training replay."""
from pathlib import Path
import os
import sys
import time

import train80_core as u
from train80_core import c, N, ROLES, SIDES, copy, files, need, arrays, pack, load, write, sha, read
import train76 as tr
import numpy as np
import psutil

INIT = ("init.npz", "init_native_view.npz", "init_native_right.npz", "init.json")


def free(cold=False):
    for i in range(4):
        ram = psutil.virtual_memory().available/2**20
        gpu = tr.first_gpu()
        if ram >= 3072 and gpu >= (1332 if cold else 768):
            return [round(ram), gpu]
        if i < 3:
            time.sleep(4)
    raise ValueError("resource pressure")


def backend(root, photo):
    free(True)
    need(os.environ.get("NVIDIA_TF32_OVERRIDE") == "0", "TF32")
    ctx = tr.backend(root, photo)
    th = tr.torch
    need(ctx["info"] == load(u.E77)["config"]["backend"] and th.get_num_threads() == 1
         and not th.backends.cuda.matmul.allow_tf32 and not th.backends.cudnn.allow_tf32,
         "runtime differs from E077")
    return ctx


def disk_pair(folder, phase):
    return [arrays(folder/(phase+side+".npz")) for side in SIDES]


def compare(x, y):
    return [tr.frame_diff(a, b) for a, b in zip(x, y, strict=True)]


def dgr_weights(model, cams, ok, first):
    """Fixed geometry, order and extinction. Derivatives give one weight sum per kernel.
    The two channels integrate over the full frame and the original training mask.
    Independently check added rows by rendering unit colours, three at a time.
    """
    th = tr.torch
    state = model.export()
    x, a, s, q = (tr.train.tensor(state[key]) for key in ("xyz", "alpha", "scale", "quat"))
    n = len(x)
    need(0 <= first <= n, "first new row")
    zero = th.zeros_like(x)
    rows = []
    for i, cam in enumerate(cams):
        mask = tr.train.tensor(ok[i])
        def paint(col, take=slice(None)):
            return cam(means3D=x[take], means2D=zero[take], opacities=a[take, None].contiguous(),
                       colors_precomp=col, scales=s[take], rotations=q[take])
        col = th.ones_like(x, requires_grad=True)
        rgb, radius, *_ = paint(col)
        jac = th.autograd.grad(rgb[0].sum()+(rgb[1]*mask).sum(), col)[0]
        sums = jac[:, :2].detach().cpu().numpy().astype(float)
        mass = sums[:, 0]
        target = float(rgb[0].detach().double().sum())
        fit = float((rgb[1].detach()*mask).double().sum())
        closure = max(abs(target-mass.sum())/max(1., target),
                      abs(fit-sums[:, 1].sum())/max(1., fit))
        need(np.isfinite(sums).all() and (sums >= 0).all() and closure < 1.e-5, "DGR weights")
        rad = radius.detach().cpu().numpy()
        need(not ((mass > 0) & (rad <= 0)).any(), "offscreen mass")
        isolated = []
        direct = []
        with th.no_grad():
            for j in range(first, n):
                single = paint(th.ones_like(x[:1]), slice(j, j+1))[0]
                isolated.append(single[0].double().sum())
            for j in range(first, n, 3):
                m = min(3, n-j)
                color = th.zeros_like(x)
                color[j:j+m] = th.eye(3, device=x.device)[:m]
                px = paint(color)[0][:m]
                direct.append(th.stack([px.double().sum((1, 2)), (px*mask).double().sum((1, 2))], 1))
            denom = th.stack(isolated).cpu().numpy() if isolated else np.zeros(0)
            ref = th.cat(direct).cpu().numpy() if direct else np.zeros((0, 2))
        need(np.allclose(ref, sums[first:], atol=1.e-6, rtol=5.e-5) and
             np.array_equal(ref > 0, sums[first:] > 0), "indicator and VJP")
        share = np.divide(ref[:, 0], denom, out=np.zeros_like(denom), where=denom > 0)
        need(np.isfinite(share).all() and share.max(initial=0) <= 1.0001, "DGR share")
        rows.append(dict(mass=mass, fit=sums[:, 1], direct=ref[:, 0], train=ref[:, 1],
                         radius=rad, isolated=denom, share=share, closure=closure))
    return {key: np.stack([r[key] for r in rows], axis=-1) for key in rows[0]}


def visible_stats(w, base, n):
    all_new = w["direct"]
    positive = (all_new > 0).all(1)
    half = (w["share"] >= .5).all(1)
    b, a = base["mass"][:n], w["mass"][:n]
    was, after = (b > 0).all(1), (a > 0).all(1)
    return dict(positive=int(positive.sum()), half=int(half.sum()),
                train=int((w["train"] > 0).all(1).sum()), weak=int((~half).sum()),
                neither=int((all_new == 0).all(1).sum()), absent=(all_new == 0).sum(0).tolist(),
                mass=all_new.sum(0).tolist(), closure=w["closure"].tolist(),
                old_before=int(was.sum()), old_after=int(after.sum()),
                old_lost=int((was & ~after).sum()), old_gained=int((~was & after).sum()),
                old_mass_drop=(b-a).sum(0).tolist(), old_loss_over_0_01=((b-a) > .01).sum(0).tolist())


def weights(ctx, root, folder, phase, origin):
    k = ctx["rig"]
    model = tr.train.Model(k, read(folder/(phase+".npz")))
    fresh = model.export()
    need(u.equal(fresh, read(folder/(phase+"_reload.npz"))), "DGR re-encoding")
    actual = tr.render(model, ctx["cam"])
    need(all(u.equal(a, b) for a, b in zip(actual, disk_pair(folder, phase), strict=True)),
         "DGR re-render")
    w = dgr_weights(model, ctx["cam"], ctx["ok"], N)
    w["near"] = u.nearby(k, fresh)
    w["id"] = fresh["id"][N:]
    w["shift_mm"] = np.linalg.norm(
        fresh["xyz"][N:].astype(float)-origin["xyz"][N:], axis=1)*1000.
    w["gray_mass"] = w["direct"]*fresh["gray"][N:, None]
    pack(folder/(phase+"_weights.npz"), **w)
    ref = arrays(root/"keep/init_weights.npz")
    stats = visible_stats(w, ref, N)
    stats.update(near=int(w["near"].sum()), no_near_both=int(
        ((~w["near"]) & (w["direct"] > 0).all(1)).sum()), shift_mm=c.dist(w["shift_mm"]))
    return stats


def init_one(ctx, root, role, parent):
    tr.boundary()
    tr.reset()
    start = time.perf_counter()
    k = ctx["rig"]
    folder = root/role
    folder.mkdir()
    state = read(root/"cpu"/role/"state.npz")
    local = dict(ctx, src=state)
    m = tr.train.Model(k, state)
    tr.pristine(m)
    native = tr.check_native(m)
    u.prefix(parent, native)
    pack(root/"ready"/(role+".npz"), **native)
    report = tr.checkpoint(folder, "init", m, local)
    tr.pristine(m)
    field = read(folder/"init.npz")
    back = read(folder/"init_reload.npz")
    fresh = tr.train.Model(k, field)
    reencoded = tr.check_native(fresh)
    tr.pristine(fresh)
    pack(folder/"init_reencoded.npz", **reencoded)
    for name in ("init", "init_reload", "init_reencoded"):
        original = arrays(root/"keep"/(name+".npz"))
        u.prefix(original, arrays(folder/(name+".npz")))
    counts = [u.old_mask(k, ctx["src"], x) for x in (state, field, back)]
    impact = weights(ctx, root, folder, "init", state)
    report.update(seed=c.SEED, empty=True, reencoding=c.movement(k, state, field),
                  native_roundtrip=c.compare(native, reencoded), visibility=impact,
                  seconds=time.perf_counter()-start, physical_bounds=counts)
    write(folder/"init.json", report)
    print("ready", role, len(field["id"])-N, impact["positive"], impact["half"], flush=True)
    return dict(added=len(field["id"])-N, actual=impact, seconds=report["seconds"],
                physical=counts, native_logits_outside_9=[
                    int((abs(native[x][N:]) > 9.).sum()) for x in ("a", "c")])


def ready(photo, root):
    cpu = u.checked(root, "cpu", True)
    ctx = backend(root, photo)
    parent = tr.train.Model(ctx["rig"], ctx["src"])
    tr.pristine(parent)
    ref = tr.pair_diff(root, "base", tr.render(parent, ctx["cam"]))
    need(all(v["changed"] == 0 for eye in ref for v in eye["delta"].values()), "original DGR")
    initial = tr.check_native(parent)
    pack(root/"parent.npz", **initial)
    del parent
    (root/"ready").mkdir()
    rows = {}
    for role in ROLES:
        free()
        rows[role] = init_one(ctx, root, role, initial)
    equivalent = u.equivalent(root)
    moves = cpu["arms"]["guard"]["moves"]
    mapping, orders = u.schedule(equivalent, moves)
    write(root/"ready.json", dict(cpu=sha(root/"cpu.json"), files=files(root), variant="raw",
                                  equivalent=equivalent, mapping=mapping, orders=orders, roles=rows,
                                  guard_moves=moves, stopped=not orders, seed=c.SEED, steps=u.STEPS))
    print("step0", sha(root/"ready.json"), mapping, flush=True)


def plan(root):
    u.checked(root, "cpu")
    ready = u.checked(root, "ready")
    need(sha(root/"ready.json") == sha(u.HOME/"ready.json") and
         sha(root/"cpu.json") == sha(u.HOME/"cpu.json"), "public step0")
    need(u.schedule(ready["equivalent"], ready["guard_moves"]) == (ready["mapping"], ready["orders"]),
         "order drift")
    return ready


def execute(ctx, root, r, b, name):
    tag, role = f"b{b}_{name}", u.origin(name)
    folder = root/tag
    folder.mkdir()
    start = time.perf_counter_ns()
    copy(root/"ready"/(role+".npz"), root/"ready"/(tag+".npz"))
    for file in INIT:
        copy(root/role/file, folder/file)
    state = read(root/"cpu"/role/"state.npz")
    tr.fit(dict(ctx, src=state), root, tag, r)
    # Measurement only, after fit. Recreate DGR from the exported scene.
    vis = weights(ctx, root, folder, "final", state)
    final = read(folder/"final.npz")
    back = read(folder/"final_reload.npz")
    c.same_ids(state, back)
    data = dict(start_ns=start, step=30, source=role, trained=sha(folder/"trained.json"),
                weights=sha(folder/"final_weights.npz"), actual=vis,
                physical=[u.mask_bounds(ctx["rig"], v).sum(0).tolist() for v in (final, back)],
                peak_working_MiB=psutil.Process().memory_info().peak_wset/2**20,
                peak_reserved_MiB=tr.torch.cuda.max_memory_reserved()/2**20,
                peak_allocated_MiB=tr.torch.cuda.max_memory_allocated()/2**20)
    data["end_ns"] = time.perf_counter_ns()
    write(folder/"complete.json", data)
    return sha(folder/"complete.json")


def blocks(photo, root, first, end):
    r = plan(root)
    need(0 <= first < end <= len(r["orders"]) == 8 and r["guard_moves"] > 0, "block range")
    previous = None
    for i in range(first):
        path = root/f"b{i}.json"
        block = load(path)
        need(block["order"] == r["orders"][i] and block["previous"] == previous and
             block["ready"] == sha(root/"ready.json"), "partial chain")
        previous = sha(path)
    ctx = backend(root, photo)
    for b in range(first, end):
        start = time.perf_counter_ns()
        order = r["orders"][b]
        completed = {}
        for name in order:
            free()
            completed[name] = execute(ctx, root, r, b, name)
        marker = root/f"b{b}.json"
        write(marker, dict(start_ns=start, end_ns=time.perf_counter_ns(), order=order,
                           previous=previous, ready=sha(root/"ready.json"), completed=completed))
        previous = sha(marker)
        print("block", b, previous, flush=True)


def main(args):
    cmd = args[0]
    root = Path(args[1])
    need(root.name == "r392-lock" and root.parent.name == "E080", "target")
    if cmd == "cpu":
        root.mkdir(exist_ok=False)
    need(root.is_dir() and not (root/"failure.json").exists() and
         not (root/"predictions.json").exists(), "closed run")
    try:
        if cmd == "cpu" and len(args) == 5:
            u.cpu(*map(Path, args[2:]), root)
        elif cmd == "ready" and len(args) == 3:
            ready(Path(args[2]), root)
        elif cmd == "blocks" and len(args) == 5:
            blocks(Path(args[2]), root, int(args[3]), int(args[4]))
        elif cmd == "seal" and len(args) == 2:
            import verify80
            verify80.seal(root)
        else:
            raise ValueError("cpu ROOT PHOTO E076 CAND | ready ROOT PHOTO | blocks ROOT PHOTO FIRST END | seal ROOT")
    except BaseException as exc:
        if not (root/"failure.json").exists():
            import traceback
            trace = [(Path(x.filename).name, x.lineno, x.name) for x in traceback.extract_tb(exc.__traceback__)]
            write(root/"failure.json", dict(stage=cmd, error=type(exc).__name__, frames=trace))
        raise


if __name__ == "__main__":
    main(sys.argv[1:])
