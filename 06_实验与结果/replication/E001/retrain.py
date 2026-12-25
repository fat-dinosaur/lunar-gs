"""Independent-compute verification: raw arrays match, runtime is per run."""
import argparse
import json
from pathlib import Path

from inputs import (ARCHIVE, HERE, LOCAL, OUTPUTS, ROOT, load_design, pinned_rows,
                    plan, read_fit, require, scenes, sha)


def check(folder):
    cfg, original = load_design()
    jobs, baseline = plan(cfg), pinned_rows()
    require(folder.resolve() != ARCHIVE.resolve(), "separate output required")
    original_meta = json.loads((ARCHIVE/"manifest.json").read_bytes())
    meta = json.loads((folder/"manifest.json").read_bytes())
    for key in ("id","kind","inputs","outputs","rows"):
        require(meta[key]==original_meta[key], "mismatch: "+key)
    require(meta["dirty_inputs"] is False, "source files changed")
    for file, expected in meta["outputs"].items():
        require(sha((folder/file).read_bytes())==expected, "changed "+file)
    require({p.stem for p in (folder/"cache").glob("*.npz")}==jobs.keys(), "fit list differs")
    run = meta["run"]
    for k in ("torch","device","cache_signature"):
        require(run[k] == original[k], "incompatible runtime: "+k)
    seconds, peak = 0., 0
    for case in jobs.values():
        _, images = scenes(cfg,case)
        data, _ = read_fit(folder/"cache"/(case.tag+".npz"),cfg,case,run,images,baseline)
        seconds += float(data["fit_seconds"])
        peak = max(peak,int(data["peak_vram_bytes"]))
    require(round(seconds,3)==run["sum_fit_seconds"] and peak==run["peak_vram_bytes"],
            "cache timing does not agree with the replay's own manifest")
    return dict(id=meta["id"], arrays=list(OUTPUTS), fields_verified_per_fit=len(OUTPUTS)+1,
                baseline_revision=original_meta["revision"], replay_revision=meta["revision"],
                replay_manifest_sha256=sha((folder/"manifest.json").read_bytes()),
                files=meta["outputs"], cases=len(jobs),
                reference_sum_fit_seconds=original["sum_fit_seconds"],
                replay_sum_fit_seconds=run["sum_fit_seconds"],
                status="byte-identical input images, fit output arrays and score tables",
                restriction="Same CPU runtime. Caches and elapsed times are not interchangeable.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--replay",required=True,type=Path)
    args=parser.parse_args()
    result = check(args.replay)
    LOCAL.mkdir(exist_ok=True,parents=True)
    text = json.dumps(result,indent=2,allow_nan=False)+"\n"
    out = LOCAL/"retrain.json"
    out.write_text(text,encoding="utf8",newline="\n")
    print(text)
