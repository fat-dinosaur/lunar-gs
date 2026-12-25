"""独立球面坐标、半平面相交和内接矩形。角度输入按东经、北纬。"""
from itertools import combinations, product
from math import atan2, cos, degrees, dist, hypot, pi, radians, sin

from objects import require

R = 1_737_400.
K = pi*R/180


def delta(a, b):
    x, y = map(radians, a)
    u, v = map(radians, b)
    # 在 a 处的单位东、北、径向基投影 b，避免近点用 acos。
    dot = sin(y)*sin(v)+cos(y)*cos(v)*cos(u-x)
    e = cos(v)*sin(u-x)
    n = cos(y)*sin(v)-sin(y)*cos(v)*cos(u-x)
    r = hypot(e, n)
    return R*atan2(r, dot), degrees(atan2(e, n)) % 180


def km(a, b):
    return delta(a, b)[0]/1000


def arc_box(p, box):
    """精确极值候选。非跨零经纬框，返回到整框的最近和最远球距。"""
    w, e, s, n = box
    x, y = p
    require(w < e and e-w < 180 and -90 <= s < n <= 90, "矩形")
    lons = [w, e]+[x+i*180 for i in range(-2, 3) if w <= x+i*180 <= e]
    d = []
    for v in lons:
        z = degrees(atan2(sin(radians(y)), cos(radians(y))*cos(radians(v-x))))
        for lat in [s, n]+[z+180*i for i in range(-2, 3) if s <= z+180*i <= n]:
            d.append(km(p, (v, lat)))
    return min(d), max(d)


def extent(pts):
    x, y = zip(*pts)
    return min(x), max(x), min(y), max(y)


def offset(base, east, north):
    """球面正解，方位自北顺时针。"""
    a, b = base
    y = radians(b)
    length = hypot(east, north)
    if length == 0:
        return a, b
    r = length/R
    c = cos(r)
    f = sin(r)/length
    x = cos(y)*c-sin(y)*north*f
    v = east*f
    return a+degrees(atan2(v, x)), degrees(atan2(sin(y)*c+cos(y)*north*f, hypot(x, v)))


def corners(r):
    return [(float(r[t+"_E"]), float(r[t+"_N"]))
            for t in ("Upper left", "Upper right", "Lower right", "Lower left")]


def inside(planes, p):
    return min(a*p[0]+b*p[1]-c for a, b, c in planes)


class Region:
    def __init__(self, xy, pair):
        self.origin = xy
        self.kx = K*cos(radians(xy[1]))
        self.planes = []
        for cam in pair:
            vertices = [self.project(v) for v in corners(cam)]
            mid = [sum(t)/4 for t in zip(*vertices)]
            for u, v in zip(vertices, vertices[1:]+vertices[:1]):
                a, b = u[1]-v[1], v[0]-u[0]
                d = a*u[0]+b*u[1]
                norm = hypot(a, b)*(1 if a*mid[0]+b*mid[1] > d else -1)
                require(all((a*x+b*y-d)/norm >= -1e-6 for x, y in vertices), "非凸角点")
                self.planes.append((a/norm, b/norm, d/norm+600))
        pts = []
        for (a, b, c), (d, e, f) in combinations(self.planes, 2):
            det = a*e-b*d
            if abs(det) < 1e-13:
                continue
            p = (c*e-b*f)/det, (a*f-c*d)/det
            if inside(self.planes, p) >= -1e-6 and all(dist(q, p) > 1e-6 for q in pts):
                pts.append(p)
        require(len(pts) >= 3, "空内区")
        x, y = [sum(t)/len(pts) for t in zip(*pts)]
        self.polygon = sorted(pts, key=lambda t: atan2(t[1]-y, t[0]-x))
        self.lonlat = [self.geographic(*u) for u in self.polygon]
        area2 = sx = sy = 0.
        for (x, y), (u, v) in zip(self.polygon, self.polygon[1:]+self.polygon[:1]):
            cross = x*v-y*u
            area2 += cross
            sx += (x+u)*cross
            sy += (y+v)*cross
        mx, my = sx/(3*area2), sy/(3*area2)
        w, e, s, n = extent(pts)
        width, height = e-w, n-s
        # 固定形心和长宽比，各个半平面直接给出缩放因子的上界。
        f = min((a*mx+b*my-c)/(abs(a)*width+abs(b)*height) for a, b, c in self.planes)
        u, v = f*width, f*height
        self.axes = (2*u/1000, 2*v/1000)
        self.rect = (*self.geographic(mx-u, my+v), *self.geographic(mx+u, my-v))
        self.area = area2/2e6
        self.allowed = self.axes[0] >= 1 and self.axes[1] >= 5

    def geographic(self, x, y):
        return self.origin[0]+x/self.kx, self.origin[1]+y/K

    def project(self, p):
        return ((p[0]-self.origin[0])*self.kx, (p[1]-self.origin[1])*K)

    def margin(self, p):
        return inside(self.planes, self.project(p))

    def ring(self, p, half=87):
        return min(self.margin(offset(p, a, b)) for a, b in product((-half, half), repeat=2))

    def perimeter(self, p):
        # 0.5 m 间距。偶数序号同时复现 1 m 版本，分别扣半步上界。
        lipschitz = max(1., (self.kx/K)/cos(radians(abs(p[1]))+121/R))
        even = odd = float("inf")
        for i in range(340):
            s = i/2-85.
            low = min(self.margin(offset(p, x, y)) for x, y in ((85, s), (-s, 85), (-85, -s), (s, -85)))
            if i % 2:
                odd = min(odd, low)
            else:
                even = min(even, low)
        return even-lipschitz/2, min(even, odd)-lipschitz/4
