"""Self-contained SVG of the committed log-spaced probe lattice."""
from base64 import b64encode
import struct
import zlib

import numpy as np

from transfer import ANGLES, WAVELENGTHS, disk


def _map(data):
    # One truecolor pixel per sampled direction and log wavelength.
    knots = [0., .1, .2, .5, 1., 1.5]
    colors = np.array([[15, 24, 56], [33, 75, 120], [18, 131, 148],
                       [78, 188, 166], [210, 223, 137], [255, 220, 73]])
    rgb = np.stack([np.interp(data, knots, c) for c in colors.T], axis=-1).astype(np.uint8)
    raw = b"".join(b"\x00"+row.tobytes() for row in rgb)
    def chunk(tag, body):
        return struct.pack(">I", len(body))+tag+body+struct.pack(">I", zlib.crc32(tag+body))
    meta = struct.pack(">2I5B", data.shape[1], data.shape[0], 8, 2, 0, 0, 0)
    payload = (b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR", meta)+chunk(b"IDAT", zlib.compress(raw, 9))
               +chunk(b"IEND", b""))
    return b64encode(payload).decode("ascii")


def chart(scans):
    out = ['<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
           'viewBox="0 0 1180 780" width="1180" height="780">',
           '<title>局部同相试波的最坏相位增益</title>',
           '<rect width="1180" height="780" fill="#fafbfc"/>',
           '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#14283d">']
    def text(x, y, content, size=15, anchor="start", bold=False):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
                   f'font-weight="{600 if bold else 400}">{content}</text>')

    def line(x1, y1, x2, y2, color="#acbdca", dash="none"):
        out.append(f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{color}" stroke-dasharray="{dash}" />')

    text(44, 42, "E008   |   同帧差分对二维试波的最坏相位增益", 25, bold=True)
    text(44, 72, "各地局部同相，去固定通道偏差。均匀圆盘直径 6 m 为合成假设。深蓝表示响应较弱。", 16)
    grid = np.searchsorted(WAVELENGTHS, 2.*2.**(np.arange(73)/12.))
    for x, label, name in [(76, "3↔4  |  612 条边，组内归一", "3-4"),
                           (654, "全部通道  |  696 条边，原权重", "all")]:
        text(x, 113, label, 18, bold=True)
        raster = scans[name]["lo"][grid]*abs(disk(WAVELENGTHS[grid], 6.))[:, None]
        out.append(f'<image x="{x}" y="126" width="468" height="292" preserveAspectRatio="none" '
                   f'style="image-rendering:pixelated" xlink:href="data:image/png;base64,{_map(raster[::-1])}"/>')
        for j in range(7):
            text(x-9, 421-48*j, f"{2**(j+1)} m", 13, "end")
            text(x+78*j, 439, f"{j*30}°", 13, "middle")
        line(x+108.71*2.6, 126, x+108.71*2.6, 418, "#ffffff", "4 4")
        line(x, 368, x+468, 368, "#ffffff", "4 4")
    text(76, 470, "虚线指示 108.71° 与波长 4 m。横轴为波矢方位，由北顺时针至东。", 14)
    for i, (color, label) in enumerate(zip(["#0f1838", "#214b78", "#128394", "#4ebca6",
                                             "#d2df89", "#ffdc49"], ["0", "0.1", "0.2", "0.5", "1", "≥1.5"])):
        x = 677+i*76
        out.append(f'<rect x="{x}" y="456" width="21" height="15" fill="{color}"/>')
        text(x+26, 469, label, 13)
    text(76, 515, "波长 4 m   |   各方位最小增益", 18, bold=True)
    for v in (0., .05, .10, .15):
        y = 701-v*960
        line(76, y, 1122, y, "#926c43" if v == .1 else "#c5d3de", "5 4" if v == .1 else "none")
        text(66, y+5, f"{v:.2f}", 13, "end")
    for j in range(7):
        text(76+1046*j/6, 722, f"{j*30}°", 13, "middle")
    index = int(np.searchsorted(WAVELENGTHS, 4.))
    for x, key, label, color in [(627, "others", "其余 84 边", "#8672aa"),
                                  (795, "3-4", "3↔4", "#da761b"), (925, "all", "全部", "#006e76")]:
        line(x, 509, x+26, 509, color)
        text(x+33, 514, label, 15)
        values = abs(float(disk(4., 6.)))*scans[key]["lo"][index]
        points = " ".join(f"{76+t*1046/180:.2f},{701-v*960:.2f}"
                          for t,v in zip(np.r_[ANGLES,180.], np.r_[values,values[0]]))
        out.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="1.8"/>')
    text(76, 760, "每 0.5° 取样，热图每倍频程 12 格。0.10 是人为弱响应线。图示只描述几何可辨识性。", 14)
    out.append("</g></svg>")
    return "\n".join(out)+"\n"
