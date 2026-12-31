"""公开证据自检。只核对本案统计和锁，不执行训练、渲染或评分。"""
import csv
import hashlib
import json
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REC = HERE.parents[1]/"records/E080"


def doc(name):
    return json.loads(name.read_text(encoding="utf8"))


def sha(name):
    return hashlib.sha256(name.read_bytes()).hexdigest()


def check():
    if not __debug__:
        raise RuntimeError("enable checks")
    cpu, ready, effects, replay, bounds = [doc(HERE/(name+".json")) for name in
                                           ("cpu", "ready", "effects", "replay", "bounds")]
    result = doc(REC/"predictions.json")
    assert sha(REC/"candidates.json") == cpu["config"]["candidate"]
    assert all(sha(ROOT/file) == digest for file, digest in cpu["config"]["code"].items())
    assert ready["cpu"] == sha(HERE/"cpu.json")
    assert result["ready"] == sha(HERE/"ready.json")
    assert effects["sha256"] == replay["predictions"] == sha(REC/"predictions.json")
    assert effects["rows_sha256"] == sha(HERE/"new.csv")
    assert replay["changed_frames"] == 0 and replay["eye_frames"] == 320
    assert result["independent_runs"] == result["distinct_traces"] == effects["runs"] == 72
    assert result["orders"] == ready["orders"] and result["mapping"] == ready["mapping"]
    assert ready["steps"] == 30 and ready["seed"] == 62 and not ready["stopped"]
    assert len(result["blocks"]) == 8
    assert all(job == src for job, src in ready["mapping"].items())
    for b, block in enumerate(result["blocks"]):
        order = ["keepA", "keepB", "guard", "ncc", "joint", "flat", "front", "color", "ncc_raw"]
        random.Random(78100+b).shuffle(order)
        assert block["order"] == order == ready["orders"][b]
        assert block["block_sha256"] == result["files"][f"b{b}.json"]
        for job in order:
            run = block["stats"][job]
            assert run["sha"] == result["files"][f"b{b}_{job}/complete.json"]
            assert run["decode_m"] <= 5.e-6 and run["seconds"] > 0
            assert bounds[job]["end_max"][2]["native_max"] == [0.]*4
    with (HERE/"new.csv").open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    for role, phase in result["initial"].items():
        group = [r for r in rows if r["role"] == role]
        n = len(group)
        assert n == cpu["arms"][role]["moves"] == phase["moves"] == effects["roles"][role]["count"]
        assert phase["actual"] == ready["roles"][role]["actual"]
        assert sum(int(x["near_init"]) for x in group) == phase["actual"]["near"]
        for i, row in enumerate(group):
            assert int(row["order"]) == i and int(row["id"]) == 16877+i
        for col, key in (("mass", "positive"), ("loss_mass", "train"), ("share", "half")):
            hits = [min(float(r[col+"_L"]), float(r[col+"_R"])) for r in group]
            assert sum(v >= .5 if key == "half" else v > 0 for v in hits) == phase["actual"][key]
        for col, key in (("end_positive_blocks", "direct"), ("end_train_blocks", "train"),
                         ("end_half_blocks", "share")):
            assert sum(int(r[col]) for r in group) == sum(effects["roles"][role][key]["count"])
    assert bounds["joint"]["end_max"][2]["ids"] == [[16902]]*8
    print("OK", len(rows), "new rows,", len(result["files"]), "digests, 72 runs, 320 eye frames")


if __name__ == "__main__":
    check()
