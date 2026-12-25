"""Original vector chart of 1 km strip summaries, no external assets."""
from math import ceil, floor

import numpy as np

from grids import H, DX, TOP, TO_LL, LEFT


def strips(z, common):
    for i in range(0, H, 250):
        sub = slice(i, min(H, i+250))
        mask = common[sub]
        _, lat = TO_LL.transform(LEFT, TOP-DX*(sub.start+sub.stop)/2)
        rec = dict(row0=i, rows=sub.stop-i, lat_deg=lat, fraction=mask.mean())
        for a, b in ("AB", "AC", "BC"):
            diff = (z[b][sub]-z[a][sub])[mask]
            for key, v in zip(("p25", "median", "p75"), np.percentile(diff, [25, 50, 75])):
                rec[f"{b}_{a}_{key}_m"] = v
        yield rec


def chart(path, rows):
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 365" width="900" height="365">',
             '<title>三产品共同质量区内各南北分段的高差中位数</title>',
             '<rect width="100%" height="100%" fill="#ffffff"/>',
             '<g font-family="Arial, Microsoft YaHei, sans-serif" font-size="15" fill="#21314b">']
    series = [("B_A", "#116b70", ""), ("C_A", "#b04127", "10 4"), ("C_B", "#7053a7", "3 4")]
    vals = [r[k+"_median_m"] for r in rows for k, _, _ in series]
    step = max(1, ceil((max(vals)-min(vals))/7))
    lo = step*floor(min(0, min(vals))/step)
    hi = step*ceil(max(0, max(vals))/step)
    x = lambda lat: 68+(lat-.3)*792/.95
    y = lambda val: 296-(val-lo)*227/(hi-lo)
    lines.append('<text x="22" y="31" font-size="18" font-weight="bold">沿纬度分段的高差中位数（m）</text>')
    for v in range(lo, hi+1, step):
        color = "#7d8da0" if v == 0 else "#e5e9ee"
        lines.append(f'<path d="M68 {y(v):.1f} H860" fill="none" stroke="{color}"/>')
        lines.append(f'<text x="51" y="{y(v)+5:.1f}" text-anchor="end">{v}</text>')
    for i in range(4, 13, 2):
        lines.append(f'<text x="{x(i/10):.1f}" y="322" text-anchor="middle">{i/10:.1f}°N</text>')
    for j, (key, color, dash) in enumerate(series):
        style = f'stroke="{color}" stroke-width="3" fill="none"'
        if dash:
            style += f' stroke-dasharray="{dash}"'
        xx = 532+116*j
        lines.append(f'<path d="M{xx} 25 h36" {style}/><text x="{xx+43}" y="30">{key.replace("_","−")}</text>')
        points = " ".join(f"{x(r['lat_deg']):.2f},{y(r[key+'_median_m']):.2f}" for r in rows)
        lines.append(f'<polyline points="{points}" {style}/>')
    lines.extend(['<text x="465" y="353" text-anchor="middle">每段约 1 km，按三者共同通过质量筛选的格点计算，未作局部配准</text>',
                  '</g></svg>'])
    path.write_text("\n".join(lines)+"\n", encoding="utf-8", newline="\n")
