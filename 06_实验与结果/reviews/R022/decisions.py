"""验证回执中的拒判链，不能从回执恢复未存储的候选。"""
import math
from identity import VIEWS, digest, encode, require

INITIAL_FAILURES = {"plane_support", "steep_or_unstable_plane", "no_clean_winners",
                    "singular_plane", "nonfinite_motion", "no_match", "empty crop"}
SEARCH = {"raw_challengers", "refined_challengers", "competitor_gap"}


def number(v):
    return type(v) in (int, float) and math.isfinite(v)


def proxy(meta, lines):
    require(meta["views"] == list(VIEWS) and encode(meta["line0"]) == encode(lines)
            and all(0 <= j <= 52224-400 for j in lines), "双景身份或起行")
    require(len(meta["strip_hashes"]) == len(meta["finite"]) == 2, "行带摘要")
    for sig in meta["strip_hashes"]:
        digest(sig)
    p = meta["h0_proxy"]
    require(set(p) == {"views", "category"} and len(p["views"]) == 2, "代理字段")
    for signal, count in zip(p["views"], meta["finite"]):
        n = signal["n"]
        require(type(count) is int and type(n) is int and 0 <= n <= count <= 400*5000
                and n <= 129**2 and count-n <= 400*5000-129**2, "有效像元计数")
        lo, mid, hi, spread = (signal[k] for k in ("p10", "p50", "p90", "spread"))
        if n:
            require(all(number(x) for x in (lo, mid, hi, spread)) and -1 <= lo <= mid <= hi <= 1
                    and abs(hi-lo-spread) <= 1e-12, "分位与极差")
        else:
            require((lo, mid, hi, spread) == (None,)*4, "空代理")
    views = p["views"]
    actual = ("partial" if min(s["n"] for s in views) < 129**2*.95 else
              "dim" if min(s["p50"] for s in views) < .02 else
              "low_contrast" if min(s["spread"] for s in views) < .01 else "other")
    require(actual == p["category"], "代理分组")
    return actual


def peak(q):
    require(set(q) == {"height_m", "bias_px", "score"} and all(number(v) for v in q.values())
            and abs(q["score"]) <= 1.00001, "峰值字段")


def separate(a, b, h, line):
    return abs(a["height_m"]-b["height_m"]) > h or abs(a["bias_px"]-b["bias_px"]) > line


def ranking(r):
    for group in (r["coarse"], r["refined"]):
        for p in group:
            peak(p)
        require(all(a["score"] >= b["score"] for a, b in zip(group, group[1:])), "峰值顺序")
    require(len(r["refined"]) <= len(r["coarse"]) <= 5, "精搜数量")
    if not r["refined"]:
        require(r["status"] == ("no_refinement" if r["coarse"] else "no_overlap"), "空峰状态")
        return None
    q = r["refined"][0]
    other = r["refined"][1]["score"] if len(r["refined"]) > 1 else -1.
    margin = min(q["height_m"]-r["first_m"], r["last_m"]-q["height_m"])
    gap = q["score"]-other
    require(r["edge_m"] == margin and r["gap"] == gap, "峰差或边界")
    expected = ("height_limit" if margin < 64 else "line_limit" if abs(q["bias_px"]) >= 35
                else "weak" if q["score"] < .38 else "ambiguous" if gap < .075 else "ok")
    require(r["status"] == expected, "粗定位状态")
    return q if expected == "ok" and len(r["refined"]) >= 2 else None


def decision(meta):
    modes = meta["modes"]
    require(set(modes) == {"intensity", "balanced"}, "模式")
    q, p = ranking(modes["balanced"]), ranking(modes["intensity"])
    status = modes["balanced"]["status"]
    if status == "ok" and q is None:
        status = "no_competitor"
    if q and p and separate(q, p, 40., 4.):
        status = "conflict"
    if status == "ok":
        raw, refined = meta["raw_challengers"], meta["refined_challengers"]
        require(len(raw) == len(refined) <= 5, "竞争者数量")
        for candidate in raw:
            peak(candidate)
            require(separate(q, candidate, 20, 3), "未分离粗峰")
        require(all(a["score"] >= b["score"] for a, b in zip(raw, raw[1:])), "竞争峰排序")
        rivals = []
        for candidate in refined:
            if candidate is None:
                continue
            peak(candidate)
            if separate(q, candidate, 20, 3):
                rivals.append(candidate["score"])
        gap = q["score"]-max(rivals) if rivals else None
        require(meta["competitor_gap"] == gap, "附加竞争差")
        status = "unresolved_competition" if gap is None else "local_competitor" if gap < .075 else "ok"
    else:
        require(not SEARCH.intersection(meta), "未接纳时不应进入额外竞争")
    require(encode(meta["chosen"]) == encode(q if status == "ok" else None), "主解错误")
    if status == "ok" and meta["status"] in INITIAL_FAILURES:
        status = meta["status"]
    require(meta["status"] == status, "最终状态与证据不合")
    sparse = meta["sparse"]
    require(isinstance(sparse["status"], str) and sparse["status"]
            and isinstance(sparse["comparison"], str) and sparse["comparison"], "稀疏诊断")
    if sparse["status"] == "ok":
        require(number(sparse["height_m"]) and number(sparse["bias_px"]), "稀疏解")
        if meta["chosen"] is not None:
            label = "conflict" if separate(q, sparse, 30., 1.5) else "consistent"
            require(label == sparse["comparison"], "稀疏冲突")
    if status != "ok":
        require(meta["estimands"] == meta["native_support"] == {} and "counts" not in meta,
                "失败后残留估计")
    return "mapped" if status == "ok" else "initial" if status in INITIAL_FAILURES else "search"
