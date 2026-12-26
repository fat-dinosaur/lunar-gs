"""Freeze E007 prediction, reduction, source identities, protocols and artificial gates."""
from storage import ROOT, HERE, EX, digest, encoded, load, save, sha
from prediction_stage import LOCK, source_list, inputs

DEPENDENCIES = {
    "01_基础知识": ["track_robustness/track_sensitivity.py","quantized_paths/paired.py",
                 "shift_nuisance/shift.py","cross_track/geometry.py","cross_track/score.py"],
    "04_月球数据": ["lalt_score_io/__init__.py","lalt_score_io/decoder.py","lalt_delivery/__init__.py",
                "lalt_delivery/_adapter.py","lalt_flags/__init__.py","lalt_flags/catalog.py","lalt_flags/flags.py"],
    "05_算法代码": ["src/lunargs/records.py","external/ts_identity.json","external/fingerprints.py",
                "external/one_comparison.py","external/accept_track.py","external/score_track.py",
                "external/compare_track.py","external/make_lock.py","external/test_comparison.py",
                "external/test_sensor.py","external/test_handoff.py","external/dryrun.py"],
    "06_实验与结果": ["protocols/E007_开发约定.md","protocols/E007_人工复核.md","protocols/E007_人工复核修订.md",
                   "protocols/E007_实施.md","reviews/R016/score.py",
                   "replication/E007_phantoms/rehearsal.json"]
}


def make():
    pred = source_list(ROOT)
    score = {k+"/"+x:digest(ROOT/k/x) for k,v in DEPENDENCIES.items() for x in v}
    gate = {}
    for version in ("paired","guarded"):
        p = EX/"replication/E007_phantoms/test"/version/"summary.json"
        g = load(p)
        if (g["proceed"] is not True or g["split"]!="test" or g["n"]!=3
                or g["locations_ok"]<2 or g["dangerous"]!=0):
            raise ValueError("closed artificial gate")
        gate[version] = digest(p)
    doc = dict(id="E007", prediction=pred, scoring=score, gates=gate,
               asset_set_sha256=sha(encoded(inputs())))
    save(LOCK,encoded(doc))
    print(digest(LOCK),len(pred),"prediction inputs,",len(score),"reduction inputs")


if __name__ == "__main__":
    make()
