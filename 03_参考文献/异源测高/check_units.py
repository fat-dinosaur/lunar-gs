"""只做解析量纲与定宽定义自检。无文件输入、网络、轨迹或观测值。"""
from math import cos, isclose, pi, radians, sqrt, tan

# 依 LALT_LGT_TS_20080307 分离标签，起点从 1 数。独立转录两列后核对。
STARTS = (1, 11, 35, 47, 59, 68, 81, 92, 103, 117, 128, 139, 150)
WIDTHS = (10, 24, 12, 12, 9, 13, 11, 11, 14, 11, 11, 11, 11)
R_M = 1_737_400
C_M_S = 299_792_458


def check(name, value, expected, unit):
    if not isclose(value, expected, abs_tol=5e-6, rel_tol=1e-9):
        raise ValueError(f"{name}: {value} != {expected}")
    print(f"{name:<28} {value:12.6f} {unit}")


def main():
    if len(STARTS) != 13 or len(WIDTHS) != 13:
        raise ValueError("标签字段数不符")
    if tuple(a + b for a, b in zip(STARTS, WIDTHS)) != STARTS[1:] + (161,):
        raise ValueError("定宽字段不连续或末字节不是 160")
    check("undefined_tail", 162 - sum(WIDTHS), 2, "bytes")
    check("table_start_one_based", 162 + 1, 163, "byte")
    # 负高程及更换参考球的纯算术例子
    h_m = -1000 * 0.125
    check("synthetic_radius", R_M + h_m, 1_737_275, "m")
    check("higher_datum_10m", R_M + h_m - (R_M + 10), -135, "m")
    check("one_microdegree", R_M * radians(1e-6), 0.030323, "m")
    check("uniform_rounding_sigma", 1 / sqrt(12), 0.288675, "m")
    check("TT_minus_UTC_20080307", 33 + 32.184, 65.184, "s")
    # 理想真空往返与时标对齐分开计算
    height = 100_000
    check("roundtrip", 2 * height / C_M_S * 1e3, 0.667128, "ms")
    check("roundtrip_error_1ns", C_M_S * 1e-9 / 2, 0.149896, "m")
    check("along_track_tag_1ms", 1540 * 1e-3, 1.54, "m")
    check("spot_diameter", 2 * height * tan(0.0002), 40.000001, "m")
    check("direction_last_digit", height * 1e-6, 0.1, "m")
    # 0.025 度仅来自文献所列平台指向知识量级，误差分布未知
    check("angle_scale_0.025deg", height * tan(radians(0.025)), 43.633234, "m")
    # 下列全为自设地形。10 m 平面偏移，分别平行于坡向与等高线
    slope = tan(radians(10))
    check("slope_along_gradient", 10 * slope, 1.763270, "m")
    check("slope_across_gradient", 10 * slope * cos(pi / 2), 0, "m")
    # 圆盘内相对中心高度 z = k*r^2，比较解析面积均值和等面积环积分
    radius, k, n = 20.0, 0.01, 1000
    mean_diff = k * radius**2 / 2
    check("bowl_disk_minus_center", mean_diff, 2, "m")
    mean_rings = sum(k * (radius * sqrt((i + 0.5) / n))**2 for i in range(n)) / n
    check("ring_integral", mean_rings, mean_diff, "m")
    # 两个同方差误差若相关，共同成分在作差时抵消
    sigma, rho = 5, 0.8
    check("diff_uncorrelated", sqrt(2) * sigma, 7.071068, "m")
    check("diff_correlated", sqrt(2 * (1 - rho)) * sigma, 3.162278, "m")


if __name__ == "__main__":
    main()
