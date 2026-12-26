"""仅用两景的标签时标和自造变量检查候选规则。无数据接口、文件或联网操作。"""
from dataclasses import dataclass, replace
from datetime import datetime
from math import isclose, isfinite, radians, sqrt, tan


@dataclass(frozen=True)
class Pair:
    """布尔量是两端及中间链条的预审结论。None 表示缺证。"""

    day: str
    dt_s: float
    separation_m: float
    adjacent: bool
    time_and_parse_ok: bool
    masks_and_domain_ok: bool
    start_s_utc: float
    status_ok: bool | None
    continuity_ok: bool | None


def classify(p: Pair) -> str:
    """只给资格分层。不接收高程、残差或模型名称。"""
    if p.day not in {"20080312", "20080326", "20080629"}:
        return "outside"
    if not (p.adjacent and p.time_and_parse_ok and p.masks_and_domain_ok):
        return "invalid"
    if not (0.90 <= p.dt_s <= 1.10 and 1350 <= p.separation_m <= 1650):
        return "outside"
    if not (0 <= p.start_s_utc < 86400 - p.dt_s):
        return "invalid"
    # 仅为预防性隔离，CK 原文的起止年份互相矛盾。两端各留 8 s。
    suspect = (p.day == "20080312" and p.start_s_utc <= 10808
               and p.start_s_utc + p.dt_s >= 5392)
    if suspect or p.status_ok is False or p.continuity_ok is False:
        return "quarantine"
    if p.day == "20080312":
        return "sensitivity"
    if p.status_ok is not True or p.continuity_ok is not True:
        return "candidate"
    return "primary"


def require(condition: bool, name: str) -> None:
    if not condition:
        raise ValueError(name)


def clock_checks() -> None:
    # 仅转录预卷、起止 UTC 与 SCLK 的时间部分，来源见 README 链接。
    stamps = (
        ("M1115627847LC", "04:22:59.463", "04:23:00.618", "04:23:59.512",
         (382681379, 28114), (382681380, 38257), (382681439, 31308)),
        ("M1115656261LC", "12:16:33.096", "12:16:34.251", "12:17:33.145",
         (382709793, 3932), (382709794, 14075), (382709853, 7126)),
    )
    raw_s = (337.6 + 92 * 128 / 15) * 1e-6
    line_s = raw_s * 1.0045
    require(isclose(raw_s * 1000, 1.1226666666666667), "exposure unit")
    require(isclose(line_s * 52224, 58.893979648), "corrected interval")
    print(f"raw={52224 * raw_s:.9f}s corrected={52224 * line_s:.9f}s")
    for name, pre, start, stop, a, b, c in stamps:
        utc = [datetime.fromisoformat("2013-02-16T" + x) for x in (pre, start, stop)]
        counts = [sec * 65536 + ticks for sec, ticks in (a, b, c)]
        for i, n in enumerate((1024, 52224)):
            elapsed = (utc[i + 1] - utc[i]).total_seconds()
            estimate = n * line_s
            err_ticks = estimate * 65536 - (counts[i + 1] - counts[i])
            require(abs(estimate - elapsed) < 0.0005, "UTC rounding")
            require(abs(err_ticks) < 1, "SCLK closure")
            print(f"{name} {n:5d} lines, model-UTC={1e6*(estimate-elapsed):.3f}us,"
                  f" model-SCLK={err_ticks:.6f} tick")


def rule_checks() -> None:
    ok = Pair("20080326", dt_s=1.0, separation_m=1500.0, adjacent=True,
              time_and_parse_ok=True, masks_and_domain_ok=True, start_s_utc=40000,
              status_ok=True, continuity_ok=True)
    tests = (
        (ok, "primary"),
        (replace(ok, day="20080629"), "primary"),
        (replace(ok, day="20080312"), "sensitivity"),
        (replace(ok, day="20080312", start_s_utc=5391), "quarantine"),
        (replace(ok, day="20080312", start_s_utc=10808), "quarantine"),
        (replace(ok, day="20080312", start_s_utc=10809), "sensitivity"),
        (replace(ok, start_s_utc=86399), "invalid"),
        (replace(ok, day="20080307"), "outside"),
        (replace(ok, continuity_ok=False), "quarantine"),
        (replace(ok, status_ok=False), "quarantine"),
        (replace(ok, status_ok=None), "candidate"),
        (replace(ok, continuity_ok=None), "candidate"),
        (replace(ok, adjacent=False), "invalid"),
        (replace(ok, masks_and_domain_ok=False), "invalid"),
        (replace(ok, time_and_parse_ok=False), "invalid"),
        (replace(ok, separation_m=1350, dt_s=0.9), "primary"),
        (replace(ok, separation_m=1650, dt_s=1.1), "primary"),
        (replace(ok, dt_s=2.0), "outside"),
        (replace(ok, separation_m=1651), "outside"),
        (replace(ok, dt_s=float("nan")), "outside"),
    )
    for i, (p, expected) in enumerate(tests):
        require(classify(p) == expected, f"case {i}")
    print(f"synthetic pair cases={len(tests)}")


def error_checks() -> None:
    for h, expected in [(50_000, 20), (100_000, 40), (150_000, 60)]:
        diameter = 2 * h * tan(0.0002)
        require(abs(diameter - expected) < 1e-5, "ideal spot diameter")
    # 同一水平偏移在两端有不同坡向投影。下列数字均为假设。
    shift_m = 20.0
    slope_term = shift_m * (tan(radians(10)) - tan(radians(-10)))
    require(isclose(slope_term, 7.053079228, abs_tol=1e-8), "gradient difference")
    print(f"opposite slopes={slope_term:.4f}m")
    for corr in (0.99, 0.0, -1.0):
        sigma = sqrt(2 * 6**2 * (1 - corr) + 2 * 2**2 + 2 / 12)
        require(isfinite(sigma) and sigma > 0, "paired SD")
        print(f"assumed correlation={corr:.2f}, difference SD={sigma:.4f}m")
    # 纯量纲示例。假设某时刻的平滑径向项为 A*cos(2*theta)。
    amplitude = 0.5
    tidal_bound = 2 * amplitude * 1500 / 1_737_400
    require(tidal_bound < 0.001, "toy spatial tide")
    print(f"toy tide spatial bound={1000*tidal_bound:.4f}mm")


if __name__ == "__main__":
    clock_checks()
    rule_checks()
    error_checks()
