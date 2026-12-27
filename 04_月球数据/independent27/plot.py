"""Deterministic SVG of the central 8 km only, without maps or images."""
import json
import sys
from shapely import LineString, Polygon, box
from screen import HERE, Obs, check, footprint, frame, read_csv


def diagram():
    src = list(map(Obs,read_csv(HERE/"observations.csv")))
    audit = json.loads((HERE/"audit.json").read_text("utf8"))["audit"]["sites"]
    line = ['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="700" viewBox="0 0 1040 700">',
            '<title>双期 NAC 光学角点覆盖示意，中心八公里</title>',
            '<rect width="1040" height="700" fill="#fff"/>',
            '<g font-family="Microsoft YaHei" fill="#17334a">']
    def text(x,y,label,size=15,attr=''):
        line.append(f'<text x="{x}" y="{y}" font-size="{size}" {attr}>{label}</text>')
    text(34,40,"四景原生足迹能否容纳同一固定窗口？",25,'font-weight="bold"')
    text(34,69,"光学目录角点估算  ·  中心局部 8 km × 8 km  ·  东向右，北向上  ·  两图同尺，区外截断")
    for i,(name,label) in enumerate((("primary","首选"),("reserve","备选"))):
        group = src[4*i:4*i+4]
        result = footprint(group)
        check(abs(result["core_km2"]-audit[name]["core_km2"])<1e-6,"wrong diagram")
        f,_ = frame(result["projection_origin"])
        cx,cy = f(result["center"])
        left,top = 58+510*i,132
        bounds = box(cx-4,cy-4,cx+4,cy+4)
        def points(coords):
            return " ".join(f"{left+54*(4+x-cx):.2f},{top+54*(4-y+cy):.2f}"
                            for x,y in coords)
        core = Polygon(list(map(f,result["core"]))).intersection(bounds)
        x,y = result["center"]
        text(left,109,f"{label}    {x:.4f}°E   {-y:.4f}°S",19,'font-weight="bold"')
        line.extend(['<g>',
                     f'<rect x="{left}" y="{top}" width="432" height="432" fill="#f5f8fc"/>',
                     f'<polygon points="{points(core.exterior.coords)}" fill="#a5e5cf" stroke="#1d795f"/>'])
        for j in range(9):
            a,b = left+54*j,top+54*j
            tone = "#96acbe" if j==4 else "#d0dae3"
            line.append(f'<path d="M {a} {top} v 432 M {left} {b} h 432" stroke="{tone}" fill="none"/>')
        for j,s in enumerate(group):
            color = "#2055a8" if j<2 else "#bd5416"
            dash = 'stroke-dasharray="9 5"' if j%2 else ''
            for a,b in zip(s.pts,s.pts[1:]+s.pts[:1]):
                side = LineString([f(a),f(b)]).intersection(bounds)
                if side.geom_type=="LineString" and not side.is_empty:
                    line.append(f'<polyline points="{points(side.coords)}" stroke="{color}" stroke-width="2.5" fill="none" {dash}/>')
        line.extend([f'<polygon points="{points(map(f,result["rectangle"]))}" stroke="#162d38" stroke-width="2.5" fill="#fff" fill-opacity="0.72"/>',
                     f'<circle cx="{left+216}" cy="{top+216}" r="3" fill="#162d38"/>',
                     '</g>'])
        for j in range(0,9,2):
            text(left+54*j,top+452,str(j-4),13,'text-anchor="middle"')
            text(left-12,top+54*j+5,str(4-j),13,'text-anchor="end"')
        text(left,613,f'全区内缩后 {result["core_km2"]:.2f} km²    矩形离最近原边 {result["clearance_km"]*1000:.1f} m',16)
    for x,color,label in ((58,"#2055a8","A 建模"),(199,"#bd5416","B 留出"),(333,"#a5e5cf","四景交集内缩 600 m"),(572,"#162d38","固定 1 km × 5 km")):
        line.append(f'<rect x="{x}" y="642" width="23" height="12" fill="{color}"/>')
        text(x+31,654,label)
    text(58,684,"每期先拍实线，后拍虚线。坐标为相对窗口中心的千米数。未核实逐行覆盖、遮挡或可匹配面积。",14)
    line.append('</g></svg>')
    return "\n".join(line)+"\n"


if __name__=="__main__":
    path = HERE/"overlap.svg"
    svg = diagram()
    if sys.argv[1:]==["--write"]:
        path.write_text(svg,encoding="utf-8",newline="\n")
    else:
        check(path.read_text("utf-8")==svg,"SVG differs")
        print("diagram PASS")
