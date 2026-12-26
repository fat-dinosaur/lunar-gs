"""R084 descriptive map and exploratory post-registration checks. No file input."""
from collections import Counter
import numpy as np


def local_contrast(rows, y, tr, dist):
    """Nearest accepted station from another track, fixed 1 km radius, with replacement."""
    candidates = np.where((tr[:, None] != tr[None, :]) & ~y[None, :], dist, np.inf)
    nearest = candidates.argmin(axis=1)
    failed = np.flatnonzero(y & (candidates[np.arange(len(y)), nearest] <= 1000))
    control = nearest[failed]
    times = Counter(control)
    weight = np.array([1/times[j] for j in control])
    for key in ("zero_box_margin_px", "box_n_64", "max_line_departure_px", "z_noise_m_per_px",
                "native_n", "oriented_n", "inliers", "nearest_m", "line_nmad_px", "b_score", "b_gap"):
        x = np.array([r["values"][key] for r in rows], dtype=float)
        d = x[failed]-x[control]
        if not np.all(np.isfinite(d)):
            raise ValueError("incomplete paired fields")
        wins = (d > 0)+.5*(d == 0)
        yield dict(field=key, pairs=len(d), controls=len(times), tracks=len(set(tr[failed])),
                   max_control_uses=max(times.values()), median_distance_m=np.median(dist[failed, control]),
                   rejected_without_control=int(y.sum()-len(d)), median_delta=np.median(d),
                   pct_greater_midtie=wins.mean()*100, pct_control_equal=np.average(wins, weights=weight)*100)


def map_svg(rows, xy, ns):
    """Schematic local geography in metres, rotated north-right, one spatial scale."""
    statuses = ("ok", "weak", "ambiguous", "line_limit", "height_limit")
    counts = Counter(r["status"] for r in rows)
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1240 388" width="1240" height="388">',
             '<title>EIMMARTA · 364 个封盘窗口，向右为北，向下为东</title>',
             '<rect width="1240" height="388" fill="white"/>',
             '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#162F45">']
    add = parts.append

    def text(x, y, label, size=15, bold=False, anchor="middle"):
        weight = 700 if bold else 400
        add(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{anchor}">{label}</text>')

    def symbol(x, y, status):
        if status == "ok":
            add(f'<circle cx="{x}" cy="{y}" r="2.8" fill="#557888"/>')
        elif status == "weak":
            add(f'<circle cx="{x}" cy="{y}" r="3.9" fill="#e65316" stroke="#ffffff" stroke-width=".6"/>')
        elif status == "line_limit":
            add(f'<path d="M{x},{y} m0,-5 5,9 -10,0 Z" fill="#7036a3"/>')
        elif status == "height_limit":
            add(f'<path d="M{x},{y} m0,-6 6,6 -6,6 -6,-6 Z" fill="#152bca"/>')
        elif status == "ambiguous":
            add(f'<path d="M{x},{y} m-4,-4 8,8 m0,-8 -8,8" stroke="#121212" stroke-width="2.5"/>')
        else:
            raise ValueError("status")

    def nx(value):
        return round(665+value*.035, 2)

    text(105, 32, "EIMMARTA   /   364 窗的拒判分布", 22, True, "start")
    text(1225, 32, "按北向坐标等量分带   ·   每带 91 窗", 16, False, "end")
    bounds = [-16000]+[(xy[ns == i, 1].max()+xy[ns == i+1, 1].min())/2 for i in (1, 2, 3)]+[16000]
    for i, (lo, hi) in enumerate(zip(bounds, bounds[1:]), 1):
        hue = "#f1f5f7" if i % 2 else "#e5edf1"
        add(f'<rect x="{nx(lo)}" y="80" width="{nx(hi)-nx(lo):.2f}" height="210" fill="{hue}"/>')
        n = sum(r["reject"] for r, q in zip(rows, ns) if q == i)
        text(nx((lo+hi)/2), 66, f"第 {i} 带    {n} / 91 拒判", 15, True)
    for km in range(-15, 16, 5):
        x = nx(km*1000)
        text(x, 309, str(km))
        add(f'<path d="M{x},80 v210" stroke="#cad6de" stroke-dasharray="3 4"/>')
    text(665, 335, "北向坐标（km） →", 15, True)
    text(12, 81, "东（km）", 14, True, "start")
    for km in range(1, 7):
        text(85, 85+km*35, str(km))
    for r, (east, north) in sorted(zip(rows, xy), key=lambda item: item[0]["reject"]):
        symbol(nx(north), round(80+east*.035, 2), r["status"])
    for j, (status, name) in enumerate(zip(statuses, ("通过", "弱匹配", "歧义", "行偏触限", "高度触限"))):
        x = 190+j*205
        symbol(x, 365, status)
        text(x+16, 371, f"{name}  {counts[status]}", 16, False, "start")
    add("</g></svg>")
    return ("\n".join(parts)+"\n").encode()
