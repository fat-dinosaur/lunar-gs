"""只查公开摘要的口径、计数和归档一致性，不读取实物。"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE/name).read_text(encoding="utf8"))


def verify():
    doc, post, cost = map(load, ("results.json", "postcheck.json", "cost.json"))
    assert hashlib.sha256((HERE/"inputs.json").read_bytes()).hexdigest() == doc["input_sha256"]
    assert doc["kernels"] == 13580 and doc["old_visible"] == 1870
    arms = doc["arms"]
    assert set(arms) == set(post) == set(cost["per_arm"]) == {
        "keep", "volume", "plane", "thin", "image", "window", "sheet"}
    renders = 1
    for arm, row in arms.items():
        t, methods = row["table"], row["results"]
        assert set(methods) == {"legacy", "local3", "stable", "joint"}
        n = t["candidates"]
        assert sum(int(k)*v for k, v in t["raw_hist"].items()) == n
        left = n - sum(t["bound_waves"])
        assert sum(int(k)*v for k, v in t["reduced_hist"].items()) == left
        assert max(map(int, t["reduced_hist"]), default=0) <= 12
        assert sum(t["reduced_hist"].values()) == t["recheck"]["components"]
        assert sum(2**int(k)*v for k, v in t["reduced_hist"].items()) == t["recheck"]["assignments"]
        assert t["open_blocks"] == t["fallback_total"] == 0
        for step in row["rounds"]:
            assert n == step["active"] and step["error"] <= 1e-10
            assert step["fail"] == step["left"] + step["right"] - step["both"]
            n -= step["fail"]
        assert methods["stable"]["moves"] == n
        assert t["upper"] == methods["joint"]["moves"] <= left
        assert t["upper"] == n + row["added_vs_stable"] - row["removed_vs_stable"] >= n
        assert methods["legacy"]["moves"] <= methods["local3"]["moves"] <= n
        for name, m in methods.items():
            a = post[arm][name]
            assert m["min_variance_m2"] > 0 and m["error"] <= 1e-10
            assert max(m["max_joint_rel"], m["max_inverse_rel"]) <= 1e-8
            assert m["moves"] == 0 or m["min_share"] >= .5
            assert m["static_old"] + m["moves"] == doc["old_visible"]
            assert max(m["lost_per_eye"]) <= m["lost"] <= sum(m["lost_per_eye"])
            assert m["lost"] == methods["stable"]["lost"]+a["lost_added"]-a["lost_saved"]
            assert m["physical_outside"] == [0, 31]
            assert a["new_outside"] == a["recovered"] == a["moved_outside"] == 0
        count = 4 + sum(step["fail"] > 0 for step in row["rounds"])
        assert count == cost["per_arm"][arm]["renders"]
        renders += count
    assert renders == cost["total_stereo_renders"]
    assert doc["volume_image_same_actions_and_shares"] and arms["volume"] == arms["image"]
    assert [x["fail"] for x in arms["volume"]["rounds"]] == [366, 19, 0]
    for name, fail, rest in [("plane", 2, 119), ("thin", 1, 118)]:
        assert arms[name]["rounds"][2]["fail"] == fail and arms[name]["cascade"] == rest
    print("OK", len(arms), "arms", renders, "stereo renders")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    verify()
