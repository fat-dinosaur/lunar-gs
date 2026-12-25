"""E008 纯合成自检。无文件、观测数据、网络或命令行输入。"""

import hashlib
import math
import statistics
import struct
import unittest
from itertools import combinations

TICKS = 1 << 32
I, U, W = -(1 << 31), TICKS - 1, 65535
# 两份公开 XML 标签的规范化字典摘要，生成规则见 RDR字段与校正.md。
SCHEMA = "1b8b8e5b7642689e05ffe662d8f9aec7ba4478e2279f144a1615a65eff06d435"


def layout():
    fields = [
        ("MET_Seconds", "i", "-", -1),
        ("Subseconds", "I", "-", None),
        ("Transmit_Time", "I", "-", None),
        ("Transmit_Time_Fractional_Seconds", "I", "-", None),
        ("Laser_Energy", "i", "nanojoules", -1),
        ("Transmit_Width", "i", "picoseconds", -1),
        ("Scaled_Spacecraft_Longitude", "i", "-", I),
        ("Scaled_Spacecraft_Latitude", "i", "-", I),
        ("Spacecraft_Radius", "I", "millimeters", U),
        ("Selenoid_Radius", "I", "millimeters", U),
    ]
    for c in range(1, 6):
        fields.extend([
            (f"Longitude_{c}", "i", "-", I),
            (f"Latitude_{c}", "i", "-", I),
            (f"Radius_{c}", "i", "millimeters", -1),
            (f"Range_{c}", "I", "millimeters", U),
            (f"Pulse_{c}", "i", "picoseconds", -1),
            (f"Energy_{c}", "I", "zeptojoules", None),
            (f"Background_{c}", "I", "counts", None),
            (f"Threshold_{c}", "I", "nanovolts", None),
            (f"Gain_{c}", "I", "-", None),
            (f"Shot_Flag_{c}", "I", "-", None),
        ])
    fields.extend([
        ("Off_Nadir_Angle", "H", "-", W),
        ("Emission_Angle", "H", "-", W),
        ("Solar_Incidence", "H", "-", W),
        ("Solar_Phase", "H", "-", W),
        ("Earth_Range", "I", "-", None),
        ("Earth_Pulse", "H", "picoseconds", W),
        ("Earth_Energy", "H", "attojoule", W),
    ])
    return fields


def flag_ok(flag, relax_previous=False):
    return (flag & (0xF4FF if relax_previous else 0xFCFF)) == 0


def adjacent(row_gap, t1, t2):
    # 同文件同轨且无重发的前提下，t1、t2 是 (整秒, 秒小数原码)。
    dt = (t2[0] - t1[0]) * TICKS + (t2[1] - t1[1])
    return row_gap == 1 and abs(dt / TICKS - 1 / 28) <= 0.001


def arc(a, b):
    # 输入为任意两点的单位向量。atan2 形式避免小角度 acos 消减。
    x, y, z = a
    u, v, w = b
    norm = math.hypot(y*w - z*v, z*u - x*w, x*v - y*u)
    return 1_737_400 * math.atan2(norm, x*u + y*v + z*w)


def track_loss(residuals):
    # 完整帧按中心到外圈的四条边聚合，再按轨聚合。
    return statistics.median(
        statistics.mean(abs(x - frame[0]) for x in frame[1:])
        for frame in residuals
    )


class SyntheticChecks(unittest.TestCase):
    def test_label_digest(self):
        types = {"i": "SignedLSB4", "I": "UnsignedLSB4", "H": "UnsignedLSB2"}
        lines, pos = [], 1
        for n, (name, code, unit, missing) in enumerate(layout(), 1):
            size = struct.calcsize("<" + code)
            null = "-" if missing is None else str(missing)
            lines.append(f"{n} {name} {pos} {size} {types[code]} {unit} {null}")
            pos += size
        self.assertEqual((len(lines), pos - 1), (67, 256))
        self.assertEqual(sum(f[3] is not None for f in layout()), 38)
        self.assertEqual(hashlib.sha256("\n".join(lines).encode()).hexdigest(), SCHEMA)

    def test_synthetic_bytes(self):
        # 仅在内存按独立给定的零基偏移写入哨兵，绝不载入归档二进制。
        buf = bytearray(256)
        struct.pack_into("<II", buf, 8, 7, 1 << 31)
        for c, offset in enumerate((76, 116, 156, 196, 236), 1):
            struct.pack_into("<I", buf, offset, (c << 16) | 0x300)
        struct.pack_into("<iiII", buf, 40, I, 0, 12345, U)
        struct.pack_into("<i", buf, 208, -1)
        struct.pack_into("<HHHHIHH", buf, 240, 123, 234, 345, W, U, W, 7)
        fields = layout()
        data = struct.unpack("<" + "".join(f[1] for f in fields), buf)
        raw = {f[0]: v for f, v in zip(fields, data, strict=True)}
        self.assertEqual(raw["Transmit_Time_Fractional_Seconds"] / TICKS, 0.5)
        self.assertEqual(raw["Longitude_1"], I)
        self.assertEqual(raw["Range_1"], U)
        self.assertEqual(raw["Radius_5"], -1)
        self.assertEqual(raw["Earth_Energy"], 7)
        self.assertEqual(raw["Solar_Phase"], W)
        for c in range(1, 6):
            self.assertEqual(raw[f"Shot_Flag_{c}"], (c << 16) | 0x300)

    def test_quality_bits(self):
        for bit in range(32):
            self.assertEqual(flag_ok(1 << bit), bit in (8, 9) or bit >= 16)
            self.assertEqual(flag_ok(1 << bit, True), bit in (8, 9, 11) or bit >= 16)
        self.assertTrue(flag_ok(0x00010300))
        self.assertFalse(flag_ok(0x0400))
        self.assertFalse(flag_ok(U))

    def test_clock(self):
        periods = [178571] * 16 + [178572] * 12
        self.assertEqual(sum(periods), 5_000_000)
        for period in set(periods):
            step = round(period * TICKS / 5_000_000)
            first = (10, TICKS - step // 2)
            second = (11, step - step // 2)
            self.assertTrue(adjacent(1, first, second))
            self.assertFalse(adjacent(2, first, second))
            self.assertFalse(adjacent(1, first, (11, second[1] + step)))
            self.assertFalse(adjacent(1, second, first))
            self.assertFalse(adjacent(1, first, first))

    def test_baseline_and_timing(self):
        theta = 25 / 1_737_400
        a, b = (-1, 0, 0), (-math.cos(theta), -math.sin(theta), 0)
        self.assertAlmostEqual(arc(a, b), 25)
        self.assertAlmostEqual(arc(b, a), 25)
        self.assertAlmostEqual(arc(a, a), 0)
        self.assertAlmostEqual(2e9 / 299_792_458, 6.67128, places=5)
        self.assertAlmostEqual(5.6094e-9 * 299_792_458 / 2, 0.841, places=3)
        self.assertAlmostEqual(52_224 * 0.8496e-3 * 1.0045, 44.569, places=3)

    def test_shared_noise(self):
        # 令每个端点依次产生单位误差，得到四条中心边对端点误差的响应。
        edges = [[int(p == c) - int(p == 0) for p in range(5)] for c in range(1, 5)]
        for i, row in enumerate(edges):
            self.assertEqual(sum(row), 0)
            for j, other in enumerate(edges):
                self.assertEqual(math.sumprod(row, other), 2 if i == j else 1)
        sigma = 0.10
        self.assertAlmostEqual(math.degrees(math.sqrt(2) * sigma / 25), 0.324, places=3)
        self.assertAlmostEqual(sigma * math.sqrt(2 * (1 - 0.8)), 0.063, places=3)

    def test_contrasts_and_bias(self):
        points = [(0, 0), (25, 0), (0, 25), (-25, 0), (0, -25)]
        h = [11 + 0.1*x - 0.2*y for x, y in points]
        shifted = [v + 100 for v in h]
        for i, j in combinations(range(5), 2):
            self.assertEqual(shifted[j] - shifted[i], (h[j] - h[0]) - (h[i] - h[0]))
        self.assertEqual((h[1] + h[3]) / 2 - h[0], 0)
        # 固定反对称偏置可精确等价于一个斜面，拟合残差无法检出。
        tilt = [0, 0.1, 0, -0.1, 0]
        for (east, _), dz in zip(points, tilt, strict=True):
            self.assertAlmostEqual(0.004 * east, dz)
        self.assertAlmostEqual(math.degrees(math.atan2(tilt[1] - tilt[3], 50)),
                               0.229, places=3)
        zero = [0] * 5
        bias = [0, 1, 0, 0, 0]
        self.assertEqual(track_loss([zero, [3] * 5]), 0)
        self.assertEqual(track_loss([bias]), 0.25)
        self.assertEqual(track_loss([zero, zero, bias]), 0)
        # 两次发射有不同的公共项，同一通道偏差稳定，真实边差变化仍保留。
        later = [v + 3 + (i == 1) * 0.5 for i, v in enumerate(h)]
        obs1 = [v + b for v, b in zip(h, bias, strict=True)]
        obs2 = [v + b for v, b in zip(later, bias, strict=True)]
        self.assertEqual((obs2[1] - obs2[0]) - (obs1[1] - obs1[0]), 0.5)


if __name__ == "__main__":
    unittest.main(argv=["synthetic"], verbosity=2)
