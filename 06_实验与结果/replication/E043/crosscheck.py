"""Cross-check after the independent readout was frozen. Never import the trainer."""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from replay import ARMS, SERIES, compare, load, passing

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RECORD = HERE.parents[1] / "records/E043"
SOURCE = ROOT / "05_算法代码"
STEPS = (0, 1, 10, 40, 80, 160)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok, item):
    if not ok:
        raise ValueError(item)


def check_public(rows):
    manifest = read(RECORD/"manifest.json")
    for key, base in (("inputs", ROOT), ("outputs", RECORD)):
        for f, digest in manifest[key].items():
            require(sha(base/f) == digest, f)
    with (RECORD/"trials.csv").open(encoding="utf-8", newline="") as f:
        table = list(csv.DictReader(f))
    trials = {(int(r["seed"]), int(r["case"]), r["mode"], int(r["step"])): r for r in table}
    require(len(table) == len(trials) == 864, "row count")
    err = Counter()
    for key, entry in rows.items():
        for step, view, rev in ((0, "start", "reverse_start"), (160, "N", "R")):
            record = trials[(*key, step)]
            fields = dict(target=entry["ref"], error=abs(entry[view]), depth=entry[view]+entry["ref"],
                          reverse_error=abs(entry[rev]), reverse_mae_grid=entry[rev+"_window"],
                          mae_grid=entry[view+"_window"], mae_inside=entry[view+"_disk"],
                          mae_buffer=entry[view+"_band"], mae_outer=entry[view+"_bg"])
            if step:
                fields.update(center_error=abs(entry["identity"]),
                              center_depth=entry["identity"]+entry["ref"])
            for name, v in fields.items():
                d = abs(v-float(record[name]))
                require(d < 1e-11, (key, name, d))
                err[name] = max(err[name], d)
        require((*key, 1) in trials, key)
    with (HERE/"states.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            key = int(r["seed"]), int(r["case"]), r["arm"], 160
            require(r["sha256"] == trials[key]["array_sha256"], key)
    summary = read(RECORD/"summary.json")
    for group, seeds in SERIES.items():
        item = summary[group]
        require(item["seeds"] == list(seeds), group)
        for arm in ARMS:
            passed = [s for s in seeds if all(passing(rows[s, i, arm], i) for i in range(6))]
            bias = sum(passing(rows[s, i, arm], i) for s in seeds for i in (0, 2, 3, 5))
            require(passed == item[arm]["passing"] and len(passed) == item[arm]["pass_count"]
                    and bias == item[arm]["bias_corrected"], (group, arm))
        for world, label in enumerate(("flat", "pit")):
            for field, name in (("identity", "center_error"), ("N", "error"), ("R", "reverse_error")):
                ref = item[label][name]
                avg, signs, strong, ranges, cases = compare(rows, seeds, world, field, "D")
                require(signs == ref["flips"], (label, name))
                if field == "identity":
                    require(strong == ref["meets_rule"], label)
                pairs = [(avg["diff"], ref["delta"]), (avg["noise"], ref["repeat"])]
                pairs.extend(zip(ranges["diff"], ref["loo_delta"]))
                for m in ARMS:
                    pairs.append((avg[m], ref["mean"][m]))
                    pairs.extend(zip(ranges[m], ref["leave_one"][m]))
                    require(len(ref["by_texture"][m]) == len(seeds), m)
                    pairs.extend(zip([c[m] for c in cases], ref["by_texture"][m]))
                for a, b in pairs:
                    require(abs(a-b) < 1e-11, (group, label, field, a, b))
                    err["summary"] = max(err["summary"], abs(a-b))
    require(summary["both_pass"] == all(summary["new"][w]["center_error"]["meets_rule"]
                                        for w in ("flat", "pit")), "joint verdict")
    print("Public table and summary maximum discrepancies (m):", dict(err))
    return trials, manifest


def builds(native, reverse, manifest):
    evidence = read(SOURCE/"official_probe/evidence.json")["environment"]
    old = native/"objects/diff_gaussian_rasterization"
    new = reverse/"reverse_dgr"
    require(sha(old/"_C.pyd") == evidence["extension_sha256"], "native")
    require(sha(new/"_C.pyd") == manifest["run"]["reverse"], "reverse")
    require(sha(old/"__init__.py") == sha(new/"__init__.py") == evidence["package_sha256"], "wrapper")
    build = (SOURCE/"stereo_gs/build43.ps1").read_text(encoding="utf-8")
    upstream = read(SOURCE/"official_probe/lock.json")["rasterizer"]
    original = native/f"diff-gaussian-rasterization-{upstream}/cuda_rasterizer/rasterizer_impl.cu"
    for path in [original] + [native/"objects"/(key+".obj") for key in
                               ("forward", "backward", "ext", "rasterize_points")]:
        require(sha(path).upper() in build, path.name)
    edited = (reverse/"rasterizer_impl.cu").read_bytes()
    edit = b" key ^= 0x00000000ffffffffULL;"
    require(edited.count(edit) == 1 and edited.replace(edit, b"") == original.read_bytes(), "edit")
    for flags in ("$flags=", "& link.exe"):
        def line(text):
            value, = [x.strip() for x in text.splitlines() if x.strip().startswith(flags)]
            return re.sub(r'"\$dest/rasterizer_impl.obj"', 'objects/rasterizer_impl.obj', value)
        require(line(build) == line((SOURCE/"official_probe/build.ps1").read_text(encoding="utf-8")), flags)
    print("Key edit, flags, object digests, Python packages and both extension digests matched.")


def trajectories(batch, trials, manifest):
    import numpy as np
    from raw import CORE, RING, T, WIN, contrast, load as arrays

    config = read(batch/"settings.json")
    require(all(v == manifest["run"][k] for k, v in config.items()), "settings mismatch")
    require(set(config) == set(manifest["run"]) - {"training", "protocol", "split"}, "settings")
    err = Counter()
    own = {m: [] for m in ARMS}
    opposite = {m: [] for m in ARMS}
    for (s, i, arm, t), record in trials.items():
        if t != 160:
            continue
        path = batch/f"{s}-{i}-{arm}"
        for name, field in (("state.npz", "array_sha256"), ("trace.json", "trace_sha256")):
            require(sha(path/name) == record[field], str(path))
        trace = read(path/"trace.json")
        require(tuple(r["step"] for r in trace) == STEPS, "steps")
        state = arrays(path/"state.npz")
        truth = 30 + 1.2 * (i//3) * T
        for r in trace:
            j = r["step"]
            key = s, i, arm, j
            require((r["seed"], r["case"], r["mode"]) == key[:3], key)
            if key in trials:
                for name, x in trials[key].items():
                    if x and name not in ("mode", "trace_sha256", "array_sha256"):
                        require(float(x) == r[name], (key, name))
            z = state[f"Nz_{j}"]
            c = state[f"xyz_{j}"][..., 2]
            mse = {v: (r["mseL_"+v]+r["mseR_"+v])/2 for v in "NR"}
            loss = {"N": mse["N"], "N2": mse["N"], "R": mse["R"], "M": sum(mse.values())/2}[arm]
            fields = dict(center_error=abs(contrast(c-truth)), error=abs(contrast(z-truth)),
                          mae_grid=abs(z-truth)[WIN].mean(), loss=state["history_160"][j])
            if j in (0, 160):
                for name, mask in (("core", CORE), ("rim", RING)):
                    fields["opacity_"+name] = state[f"alpha_{j}"][mask].mean()
                    for k, dim in enumerate("xyz"):
                        fields["s"+dim+"_"+name] = state[f"sigma_{j}"][..., k][mask].mean()
            for name, val in fields.items():
                require(abs(val-r[name]) < 1e-11, (key, name))
                err[name] = max(err[name], abs(val-r[name]))
            require(abs(loss-r["loss"]) < 1e-8, (key, "loss"))
            err["eyes_loss"] = max(err["eyes_loss"], abs(loss-r["loss"]))
        # The VJP arrays store the NEGATIVE z-gradient. On the first step Adam
        # has no running history. For M the gradient is averaged before Adam.
        g, h = state["NN_0"], state["RR_0"]
        directions = {"N": g, "N2": g, "R": h, "M": (g+h)/2}
        actual = state["xyz_1"][..., 2] - state["xyz_0"][..., 2]
        for mode in ("NN", "NR", "RN", "RR"):
            require(abs(contrast(state[mode+"_0"])-trace[0]["g_"+mode]) < 1e-12, mode)
        def discrepancy(grad):
            return abs(actual - 0.009375*grad/(abs(grad)+1e-8)).max()
        own[arm].append(discrepancy(directions[arm]))
        if i != 1:
            opposite[arm].append(min(discrepancy(directions[m]) for m in ("N", "M", "R")
                                     if m != ("N" if arm == "N2" else arm)))
    print("Trajectory peaks:", dict(err))
    for arm in ARMS:
        require(len(own[arm]) == 72 and len(opposite[arm]) == 60, arm)
        require(max(own[arm]) < 3e-6 and min(opposite[arm]) > max(own[arm]), arm)
        print(arm, "first z-step, max matched and min other max error (m)",
              max(own[arm]), min(opposite[arm]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path)
    parser.add_argument("--builds", type=Path, nargs=2, metavar=("NATIVE", "REVERSE"))
    args = parser.parse_args()
    trials, manifest = check_public(load(HERE))
    if args.builds:
        builds(*args.builds, manifest)
    if args.batch:
        trajectories(args.batch, trials, manifest)
