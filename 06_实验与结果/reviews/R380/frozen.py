"""R380 单次无标签全场验证。白名单逐文件核对，不启动原试验。"""
from collections import Counter
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import time

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_THREAD_LIMIT"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
START = time.perf_counter()
CPU = time.process_time()

import numpy as np
import psutil
import scipy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT/"05_算法代码/ellipsoid_gs"))
import train76_core as c
from visibility77 import Selector, shares, rc, EPS, BUDGET

ARMS = ("keep", "volume", "plane", "thin", "image", "window", "sheet")
FILES = ["base.npz", "camera.json", "cpu.json"] + [
    f"cpu/{arm}/{name}.npz" for arm in ARMS for name in ("decision", "state", "visibility")]
SHA = "d0500839f3d12e7662dcf8ac9ec2503153f8dc03849ec3647ccb5037aa550aa2"
need = c.need
now = time.perf_counter


def dump(path, obj):
    with path.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def measure():
    peak = psutil.Process().memory_info().peak_wset
    elapsed = now()-START
    need(peak <= 1536*1024**2, "working set")
    need(elapsed <= 1200., "time budget")
    return dict(wall_s=round(elapsed, 4), cpu_s=round(time.process_time()-CPU, 4),
                peak_MiB=round(peak/1024**2, 3))


def histogram(items):
    return {str(k): v for k, v in sorted(Counter(items).items())}


def verify_files(lock):
    manifest = HERE/"inputs.json"
    need(c.sha(manifest) == SHA, "manifest fingerprint")
    expected = c.load(manifest)
    need(set(expected) == set(FILES), "whitelist")
    for name in FILES:
        need(c.sha(lock/name) == expected[name], "sealed input mismatch "+name)


def inputs(folder, arm, old):
    with np.load(folder/"decision.npz", allow_pickle=False) as f:
        reason, proposed, delta = (f[key] for key in ("reason", "proposed", "delta"))
    with np.load(folder/"visibility.npz", allow_pickle=False) as f:
        before, after = f["before"], f["after"]
    start = np.isin(reason, ["move", "post_occluded", "cascade"])
    step = np.where(start, proposed, 0.)
    need(np.array_equal(before, old) and (before[start] >= .5).all(), "before")
    need(np.array_equal(start, step != 0.) and np.isin(step, np.arange(-3.5, 4., .5)).all(),
         "nonzero interior proposals")
    need(arm != "keep" or (reason == "keep").all(), "keep action")
    return step, reason, delta, after, c.read(folder/"state.npz")


def recheck_small(s, joint, stats):
    """固定外部分量，对约化后至多 12 个变量的分量逐一枚举，不走搜索树。"""
    _, _, _, groups = s.reduce()
    checked = assignments = 0
    for group, (_, _, best, upper) in zip(groups, stats["search"], strict=True):
        if len(group) > 12:
            continue
        optimum = -1
        trial = joint.copy()
        for bits in itertools.product([False, True], repeat=len(group)):
            trial[group] = bits
            targets = group[trial[group]]
            assignments += 1
            if (s.values(trial, targets) >= .5).all():
                optimum = max(optimum, sum(bits))
        need(optimum == best == upper, "small component optimum")
        checked += 1
    return dict(components=checked, assignments=assignments)


def replay(s, history, reason, masks, delta, stable_vis):
    """独立从全开起逐轮整场重算，核对每个失败身份与左右眼和第 3 轮回退。"""
    current = np.ones(s.size, bool)
    rejected = np.zeros_like(current)
    cascaded = np.zeros_like(current)
    rounds = []
    for j, (trial, bad, failed) in enumerate(history):
        need(np.array_equal(current, trial), "round input")
        if bad.any():
            actual = shares(rc.views(s.rig, rc.transport(s.rig, s.source, s.delta(current))))
        else:
            need(np.array_equal(current, masks["stable"]), "stable replay")
            actual = stable_vis
        v = actual[s.idx[current]]
        gap = float(np.abs(v-s.values(current)).max(initial=0.))
        loss = v < .5
        need(gap <= EPS and np.array_equal(loss, failed), "round renderer")
        lost = np.zeros_like(current)
        lost[current] = loss.any(1)
        need(np.array_equal(bad, lost), "declined IDs")
        rounds.append(dict(active=int(current.sum()), fail=int(lost.sum()),
                           left=int(loss[:, 0].sum()), right=int(loss[:, 1].sum()),
                           both=int(loss.all(1).sum()), error=gap))
        current &= ~lost
        if j < 3:
            rejected |= lost
        if j == 2 and lost.any():
            cascaded[:] = current
        measure()
    need(np.array_equal(current, masks["stable"]), "unstable end")
    for m, label in [(rejected, "post_occluded"), (cascaded, "cascade"), (masks["legacy"], "move")]:
        need(np.array_equal(m, reason[s.idx] == label), "legacy reason "+label)
    need(np.array_equal(s.delta(masks["legacy"]), delta), "legacy step")
    return rounds, int(cascaded.sum())


def render_stats(old, pair):
    result = []
    for a, b in zip(old, pair, strict=True):
        valid = (a["z"] > 0.) & (b["z"] > 0.)
        gap = np.abs(b["z"][valid]-a["z"][valid])*1000
        need(all(np.isfinite(v).all() for v in b.values()), "nonfinite render")
        result.append(dict(common=int(valid.sum()), changed_above_0_1mm=int((gap > .1).sum()),
                           max_z_mm=float(gap.max(initial=0.)),
                           max_alpha=float(abs(b["alpha"]-a["alpha"]).max()),
                           max_gray=float(abs(b["image"]-a["image"]).max())))
    return result


def validate_output(s, m, file, before, old, prior=None):
    dst, pair, error = s.export(m, file)
    vis = shares(pair)
    if prior is not None:
        after, state = prior
        need(np.array_equal(vis, after), "legacy visibility")
        need(all(np.array_equal(dst[key], state[key]) for key in c.KEYS), "legacy state")
    delta = s.delta(m)
    info = c.movement(s.rig, s.source, dst, delta)
    moving = delta != 0.
    static = ~moving & c.visible(old)
    disappear = static & ~c.visible(vis)
    drop = old.min(1)-vis.min(1)
    chosen = vis[moving]
    row = dict(moves=info["moved"], min_share=float(chosen.min()) if chosen.size else None,
               error=error, static_old=int(static.sum()), lost=int(disappear.sum()),
               max_static_drop=float(drop[static].max(initial=0.)),
               lost_per_eye=(static[:, None] & (vis < .5)).sum(0).tolist(),
               reordered=info["rank"]["changed"], min_variance_m2=info["min_variance_m2"],
               physical_outside=info["physical_outside"], max_joint_rel=info["joint_rel"]["max"],
               max_inverse_rel=info["reverse_rel"]["max"], eyes=render_stats(before, pair),
               sha256=c.sha(file))
    return row, vis


def experiment(k, src, before, folder, out, arm):
    start = now()
    old = shares(before)
    step, reason, delta, after, state = inputs(folder, arm, old)
    t = now()
    s = Selector(k, src, step)
    built = now()
    masks, history, stats = s.solve(BUDGET)
    solved = now()
    small = recheck_small(s, masks["joint"], stats)
    enumerated = now()
    out.mkdir()
    report, vis = {}, {}
    # 各臂各方法都独立落盘和重渲染，即使最终选择相同。
    for p, m in masks.items():
        report[p], vis[p] = validate_output(s, m, out/(p+".npz"), before, old,
                                           (after, state) if p == "legacy" else None)
        measure()
    rendered = now()
    rounds, cascade = replay(s, history, reason, masks, delta, vis["stable"])
    verified = now()
    c.pack(out/"proof.npz", index=s.idx, proposed=step, **masks,
           **{name+"_share": v for name, v in vis.items()})
    a, b = masks["stable"], masks["joint"]
    need(b.sum() >= a.sum() and b.sum() <= stats["upper"], "cardinality")
    search = stats.pop("search")
    sizes = stats.pop("raw_sizes")
    stats.update(raw_hist=histogram(sizes), reduced_hist=histogram(x[0] for x in search),
                 nodes=sum(x[1] for x in search), open_blocks=sum(x[2] < x[3] for x in search),
                 recheck=small, fallback_total=s.fallbacks)
    row = dict(rounds=rounds, cascade=cascade, table=stats, results=report,
               added_vs_stable=int((b & ~a).sum()), removed_vs_stable=int((a & ~b).sum()),
               proof_sha256=c.sha(out/"proof.npz"))
    dump(out/"check.json", row)
    cost = dict(read_s=t-start, build_s=built-t, solve_s=solved-built,
                enumerate_s=enumerated-solved, controls_s=rendered-enumerated,
                replay_s=verified-rendered, total_s=now()-start,
                renders=4+sum(r["fail"] > 0 for r in rounds)+s.fallbacks)
    return row, {key: round(value, 5) for key, value in cost.items()}


def run(lock, out):
    out.mkdir(exist_ok=False, parents=True)
    verify_files(lock)
    k = c.Rig(**c.load(lock/"camera.json")["camera"])
    base = c.read(lock/"base.npz")
    need(c.validate(base) == 13580 and (k.width, k.height) == (1281, 385), "shape")
    before = rc.views(k, base)
    rows, timing = {}, {}
    init = now()-START
    for arm in ARMS:
        rows[arm], timing[arm] = experiment(k, base, before, lock/"cpu"/arm, out/arm, arm)
        counts = [item["moves"] for item in rows[arm]["results"].values()]
        print(arm, counts, measure(), flush=True)
    with np.load(out/"volume/proof.npz") as v, np.load(out/"image/proof.npz") as i:
        same = all(np.array_equal(v[key], i[key]) for key in v.files)
    report = dict(input_sha256=SHA, kernels=len(base["id"]), old_visible=int(c.visible(shares(before)).sum()),
                  volume_image_same_actions_and_shares=same, arms=rows)
    dump(out/"results.json", report)
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    dump(out/"cost.json", dict(**measure(), init_s=round(init, 5), per_arm=timing,
                               total_stereo_renders=1+sum(r["renders"] for r in timing.values()),
                               bytes_before_cost=size, numpy=np.__version__, scipy=scipy.__version__,
                               python=sys.version.split()[0]))


if __name__ == "__main__":
    if len(sys.argv) != 3 or not sys.argv[2].isascii() or not sys.argv[2].isalnum():
        raise SystemExit("frozen.py LOCK FRESH_RUN_NAME")
    run(Path(sys.argv[1]), ROOT/"local"/sys.argv[2])
