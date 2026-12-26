"""E027 固定分母的组票与分层汇总。输入是逐景计分器的原始行。"""
from collections import Counter
from math import fsum, isfinite

from scipy.stats import beta


METHODS = ("plane", "full", "signed", "strict")
FAMILIES = ("smooth", "crater", "rim", "rough")
CONDITIONS = ("nominal", "middle", "stress")
MM = .001
# strict 的整景、B 和 |B−A| 退步与证书失守均计入，各项使用协议的绝对容差。
FAIL = ("worse", "gap", "B_worse", "amp_abs_worse", "B_gap", "amp_gap")
COUNTS = ("useful", "central", "shape", "same", "worse", "amp_worse", "strict",
          "lossy", "action", "gap", "miss", "B_worse", "amp_abs_worse", "B_gap", "amp_gap")
MEANS = ("h", "d", "gain_h", "gain_d", "inner_h", "inner_d", "a", "b", "c",
         "p", "l", "B_gain_m", "amp_gain_m")
MIN_SCENES = {"useful": 2, "central": 2, "shape": 2, "same": 1,
              "useful_B_1mm": 1, "useful_amp_1mm": 1}


def _check_row(r):
    """空白是无声明。尤其 signed 停步有零界，行动没有绝对幅度界。"""
    m = r["method"]
    moving = r["action"]
    risk = m != "plane"
    signed = m in ("signed", "strict")
    absolute = m == "strict" or (m == "signed" and moving == 0)
    expected = {"miss": risk, "action": risk, "gap": risk, "B_gap": signed, "amp_gap": absolute}
    for k in COUNTS:
        if r[k] not in ((0, 1) if expected.get(k, True) else ("",)):
            raise ValueError(f"invalid E027 flag {m}/{k}")
    for k, present in (("lb_h", risk), ("lb_d", risk), ("B_gain_lb_m", signed),
                       ("amp_gain_lb_m", absolute)):
        v = r[k]
        if not present:
            if v != "":
                raise ValueError(f"unexpected E027 bound {m}/{k}")
        elif v == "" or v is None or not isfinite(v) or (not moving and v != 0):
            raise ValueError(f"invalid E027 bound {m}/{k}")
    if r["same"] != int(r["useful"] and r["central"] and r["shape"]):
        raise ValueError("same requires all three benefits on one scene")


def _mm(r, key):
    bound = r[key + "_gain_lb_m"]
    return int(bound != "" and bound >= MM)


def _votes(r):
    return dict(useful=r["useful"], central=r["central"], shape=r["shape"],
                same=r["same"], useful_B_1mm=r["useful"] * _mm(r, "B"),
                useful_amp_1mm=r["useful"] * _mm(r, "amp"))


def group_scores(rows, n):
    if n <= 0 or len(rows) != n * len(FAMILIES) * len(CONDITIONS) * len(METHODS):
        raise ValueError("E027 row count")
    index = {}
    for r in rows:
        key = (r["group"], r["family"], r["regime"], r["method"])
        g, f, c, m = key
        if (key in index or g not in range(n) or f not in FAMILIES
                or c not in CONDITIONS or m not in METHODS):
            raise ValueError(f"duplicate or unexpected E027 cell {key!r}")
        _check_row(r)
        index[key] = r

    groups = []
    for g in range(n):
        item = {"group": g}
        for c in CONDITIONS:
            # H1 仅使用 stress_failure，另两制度是同规则诊断。
            cells = [index[g, f, c, "strict"] for f in FAMILIES]
            item[c + "_failure"] = int(any(r[k] for r in cells for k in FAIL))
            item[c + "_miss"] = int(any(r["miss"] for r in cells))
        for m in METHODS:
            cells = [index[g, f, c, m] for f in FAMILIES[1:] for c in CONDITIONS[1:]]
            ballots = [_votes(r) for r in cells]
            for k, minimum in MIN_SCENES.items():
                count = sum(int(v[k]) for v in ballots)
                item[m + "_" + k + "_count"] = count
                item[m + "_" + k] = int(count >= minimum)
            item[m + "_lossy"] = sum(int(r["lossy"]) for r in cells)
        groups.append(item)
    return groups


def _paired(groups, left, right):
    gained = [r["group"] for r in groups if r[left] > r[right]]
    lost = [r["group"] for r in groups if r[left] < r[right]]
    return dict(left=left, right=right, gained=gained, lost=lost,
                net=len(gained)-len(lost), ties=len(groups)-len(gained)-len(lost),
                tied=[r["group"] for r in groups if r[left] == r[right]])


def summarize(rows):
    """全分母统计。可选指标另给声明数，防止未声明被误读为零误差。"""
    n = len(rows)
    out = dict(n=n, why=dict(sorted(Counter(r["why"] for r in rows).items())))
    for k in COUNTS:
        observed = [int(r[k]) for r in rows if r[k] != ""]
        out[k] = sum(observed) if observed else None
    for k in MEANS:
        out[k] = fsum(float(r[k]) for r in rows) / n
    for k in ("lb_h", "lb_d", "B_gain_lb_m", "amp_gain_lb_m"):
        observed = [float(r[k]) for r in rows if r[k] != ""]
        out[k + "_n"] = len(observed)
        out[k] = fsum(observed) / n if len(observed) == n else None
    for k in ("B", "amp"):
        out[k + "_1mm"] = sum(_mm(r, k) for r in rows)
        out["useful_" + k + "_1mm"] = sum(int(r["useful"]) * _mm(r, k) for r in rows)
    return out


def summarize_all(rows, n, dev):
    if n != (4 if dev else 64):
        raise ValueError("E027 split size")
    groups = group_scores(rows, n)
    fails = sum(r["stress_failure"] for r in groups)
    upper = 1.0 if fails == n else float(beta.ppf(.95, fails + 1, n - fails))
    votes = {k: {m: sum(r[m + "_" + k] for r in groups) for m in METHODS}
             for k in MIN_SCENES}
    pairs = {"H4": _paired(groups, "strict_same", "full_same"),
             "H5": _paired(groups, "signed_useful_B_1mm", "strict_useful_B_1mm")}
    # H1 是唯一推断检验。H2–H5 为工程门槛，开发组不判通过。
    passed = None if dev else dict(H1=upper <= .05,
        H2=votes["useful_amp_1mm"]["strict"] >= 16, H3=votes["useful"]["strict"] >= 32,
        H4=pairs["H4"]["net"] >= 8, H5=pairs["H5"]["net"] >= 8)
    details = {}
    for c in CONDITIONS:
        subset = [r for r in rows if r["regime"] == c]
        item = dict(failure_groups=sum(r[c + "_failure"] for r in groups),
                    miss_groups=sum(r[c + "_miss"] for r in groups))
        for f in ("all", *FAMILIES):
            item[f] = {m: summarize([r for r in subset if r["method"] == m
                                     and (f == "all" or r["family"] == f)]) for m in METHODS}
        details[c] = item
    relief = {m: summarize([r for r in rows if r["regime"] != "nominal"
                            and r["family"] != "smooth" and r["method"] == m])
              for m in METHODS}
    summary = dict(id="E027", split="development" if dev else "evaluation",
                   n=n, scenes=n*12, rows=len(rows), failures=fails, upper=upper,
                   votes=votes, pairs=pairs, relief=relief, passed=passed, details=details)
    return groups, summary
