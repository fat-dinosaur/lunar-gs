"""R387 公开数字自检。可额外传入本次只读成果根，核对 80 个文件的指纹。"""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def load(p):
    return json.loads(p.read_text(encoding="utf8"))


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def summary(root):
    doc = load(root/"results.json")
    times = load(root/"cost.json")
    doc["input"].pop("camera")
    for row in [times, *times["arms"].values()]:
        row.pop("free_MiB")
    doc["cost"] = times
    return doc


def verify(root=None):
    if not __debug__:
        raise RuntimeError("assertions required")
    data = load(HERE/"results.json")
    verified = load(HERE/"verification.json")
    manifest = load(HERE/"manifest.json")
    files = manifest["files"]
    assert sha(HERE/"manifest.json") == verified["manifest_sha256"]
    assert len(files) == verified["files"] == 80
    assert manifest["inputs"] == data["input"]["input_hashes"]
    published = load(HERE.parent/"R384/support.json")
    assert all(published[k]["sha256"] == v for k, v in manifest["inputs"].items())
    if root is not None:
        assert sha(root/"manifest.json") == verified["manifest_sha256"]
        assert all(sha(root/key) == val for key, val in files.items())
        assert summary(root) == data
    totals = data["input"]["loss_pixels"]
    old = data["input"]["old_pixels"]
    assert totals == [196608, 724608] and old == [50836, 47823]
    assert data["input"]["outside_legacy"] == 44785 and data["input"]["d_nonpositive"] == 529
    sizes = dict(sparse=50836, swap=50836, nearest=196608, row=196608, repeat=196608)
    assert set(data["rows"]) == set(sizes)
    for name, n in sizes.items():
        arm = data["rows"][name]
        assert max(arm["seed_error_px"]) < .002
        assert files[name+"/encoded.npz"] == files[name+"/initial.npz"]
        assert files[name+"/restart.npz"] == files[name+"/initial_params.npz"]
        assert all(effect["changed"] > 0 for effect in arm["effects"].values())
        assert len(arm["max_gradient_norm"]) == 6 and min(arm["max_gradient_norm"]) > 0
        scores = []
        for stage in ("initial", "final"):
            re = verified["arms"][name][stage]
            row = arm[stage]
            assert row["kernels"] == n and row["eigen_m2"][0] > 0 and re["min_eigen_m2"] > 0
            assert re["px"] < .002 and max(row["mass_relative"]) <= 1.e-5
            for chk in row["reload"]+re["checks"]:
                assert chk["max_gray"] < 1.e-5 and chk["max_alpha"] < 1.e-5
                assert chk["max_z_mm"] < .02 and chk["lost"] == chk["gained"] == 0
                assert chk["common"] > 0
            support = row["support"]
            assert support["prior"]["n"]+support["added"]["n"] == n
            for g in ("prior", "added"):
                a = support[g]
                assert a["n"] == sum(a[key] for key in ("both", "left", "right", "neither"))
            for i, eye in enumerate(row["eyes"]):
                assert eye["full"]["n"] == totals[i] and eye["prior"]["n"] == old[i]
                for key in ("n", "positive", "half"):
                    assert eye["full"][key] == eye["prior"][key]+eye["rest"][key]
                for r in eye.values():
                    assert 0 <= r["half"] <= r["positive"] <= r["n"]
                assert abs(eye["full"]["mse"]*totals[i]-
                           sum(eye[g]["n"]*eye[g]["mse"] for g in ("prior", "rest"))) < 1.e-7
            scores.append(sum(g["full"]["mse"] for g in row["eyes"])/2)
        print(name, n, *[round(score, 10) for score in scores])
    for f in ("initial.npz", "initial_params.npz", "providers.npz", "seed.npz"):
        assert files["nearest/"+f] == files["repeat/"+f]
    assert data["pairs"]["nearest_repeat"]["initial"]["equal"] == 196608
    assert 196608-data["pairs"]["nearest_row"]["initial"]["equal"] == data["input"]["different_D"]
    assert data["pairs"]["sparse_swap"]["initial"]["equal"] == 50836-data["input"]["relocated"]
    print("OK", "manifest and sealed outputs" if root else "public summaries only")


if __name__ == "__main__":
    verify(Path(sys.argv[1]) if len(sys.argv) == 2 else None)
