"""No EXR access. Run with and without --verify before separate evaluation."""
import argparse
import json
from inputs import CACHE, HERE, TARGETS, archives, development, np, ranges, save, inventory
from adapter import prepare, solve


def hash_array(arr):
    return ranges.digest(np.ascontiguousarray(arr, dtype="<f8").tobytes())


def signature(data):
    return {k: hash_array(v) for k, v in sorted(data.items())}


def scenario(i, cams, imgs):
    tile, rect, report = prepare(cams, imgs)
    if tile is None:
        return dict(status="anchor_failed", **report), {}
    results = solve(tile, rect)
    arrays = {f"{case}_{key}": arr for case, predictions in results.items()
              for key, arr in predictions.items()}
    arrays["plane"] = np.zeros_like(arrays["AA_match"])
    report.update(status="ready", hashes=signature(arrays), rectified_hash=hash_array(rect))
    return report, arrays


def run():
    report = {}
    for name, ids, z in archives():
        if name != "dynamic":
            continue
        for i in TARGETS:
            cameras, images, _ = development(z, i)
            entry, arrays = scenario(i, cameras, images)
            report[str(i)] = entry
            if arrays:
                np.savez(CACHE / f"pred_{i}.npz", **arrays)
            print(i, entry["status"], flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for filename, content in (("exposed.json", inventory()), ("predictions.json", run())):
        save(CACHE / filename, content)
        if args.verify and (json.loads((HERE / filename).read_text(encoding="utf-8")) !=
                            json.loads((CACHE / filename).read_text(encoding="utf-8"))):
            raise ValueError("changed inventory or predictions: "+filename)
    print("OK")
