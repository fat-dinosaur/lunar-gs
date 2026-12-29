"""R323 | Draw a calibrated patch of the archived E061 centre field, offline."""
import argparse
from hashlib import file_digest
from io import BytesIO
from itertools import combinations
import os
from pathlib import Path
import warnings

HERE = Path(__file__).resolve().parent
LOCAL = HERE.parents[2] / 'local/fig323'
for var in ('OMP', 'NUMEXPR', 'OPENBLAS', 'MKL', 'BLIS'):
    os.environ[var + '_NUM_THREADS'] = '1'
os.environ['MPLCONFIGDIR'] = str(LOCAL / 'mpl')
os.environ['MPLBACKEND'] = 'Agg'
import numpy as np
from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Ellipse, FancyArrowPatch, Rectangle

DIGEST = '55d0b8bc8dc030028c23f8c023320d2fcfaf5e1e9d193f853e92b86853d8d4fa'
W, H = 183, 166
INK, NOTE, RULE = '#142f40', '#486373', '#c7d6dc'
BLUE, RED, TEAL = '#195a87', '#be421a', '#00746b'
RAMP = LinearSegmentedColormap.from_list('Z', ['#253968', '#23658a', '#198f92', '#91c9a5', '#fee28d'])
MID = 40


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def select(uv):
    u, v = uv.T
    check(u.dtype.kind in 'iu' and (v.min(), v.max()) == (480, 543), 'strip')
    grid = np.full((64, u.max()-u.min()+1), -1)
    grid[v-480, u-u.min()] = np.arange(len(uv))
    check((grid >= 0).sum() == len(uv), 'unique pixels')
    b = np.pad((grid >= 0).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    n = b[33:, 33:] + b[:-33, :-33] - b[33:, :-33] - b[:-33, 33:]
    y, x = np.nonzero(grid[16:-16, 16:-16] >= 0)
    dist = (2*x+33-grid.shape[1])**2 + (2*y+33-grid.shape[0])**2
    i = np.lexsort((x, y, dist, -n[y, x]))[0]
    x0, y0 = x[i], y[i]
    ids = grid[y0:y0+33:4, x0:x0+33:4].ravel()
    check(n[y0, x0] == 1089 and (ids >= 0).all() and tuple(uv[ids[MID]]) == (1151, 511), 'crop')
    print('support, complete windows, centre:', len(uv), (n == 1089).sum(), uv[ids[MID]])
    return ids


def data(path):
    with path.open('rb') as f:
        check(file_digest(f, 'sha256').hexdigest() == DIGEST, 'E061 hash mismatch')
        f.seek(0)
        with np.load(f, allow_pickle=False) as z:
            uv = z['uv']
            ids = select(uv)
            xyz, d = z['xyz'], z['center']
            normal, cov, prec = (z[key][ids] for key in ('normal', 'covariance', 'precision'))
    # Recover only the projection from stored centres, without a camera file.
    check((xyz[:, 2] > 0).all() and np.ptp(d*xyz[:, 2]) < 1e-9, 'depth')
    def plane(p):
        return p[..., :2]/p[..., 2:]
    ratios = plane(xyz)
    focal, principal = np.array([np.polyfit(ratios[:, j], uv[:, j], 1) for j in range(2)]).T
    def project(p):
        return plane(p)*focal + principal
    err = np.max(abs(project(xyz)-uv))
    check(err < 1e-8 and (focal > 0).all(), 'camera fit')
    print('reprojection (px)', err)
    xyz, uv = xyz[ids], uv[ids]
    vals, vec = np.linalg.eigh(cov)
    check(np.max(abs(cov-cov.swapaxes(1, 2))) < 1e-16 and np.max(abs(vals[:, 0])) < 1e-16
          and np.min(vals[:, 1]) > 0, 'rank two')
    check(np.max(abs(np.linalg.norm(normal, axis=1)-1)) < 1e-12 and
          np.min(np.sum(normal*xyz, axis=1)) > 0 and
          np.max(abs(cov @ normal[:, :, None])) < 1e-16, 'normal')
    basis = vec[:, :, 1:] * np.sqrt(vals[:, None, 1:])
    jac = np.concatenate((np.tile(np.eye(2), (len(uv), 1, 1)), -plane(xyz)[..., None]), axis=2)
    jac *= (focal / xyz[:, 2:])[..., None]
    image_cov = jac @ cov @ jac.swapaxes(1, 2)
    check(np.max(abs(image_cov-np.linalg.inv(prec))) < 1e-10, 'local image covariance')
    angle = np.arange(40)*(2*np.pi/40)
    offsets = (basis @ np.array([np.cos(angle), np.sin(angle)])).swapaxes(1, 2)
    check(np.max(abs(np.einsum('nki,nij,nkj->nk', offsets, np.linalg.pinv(cov, hermitian=True),
                               offsets)-1)) < 1e-10, 'kernel contour')
    rings = xyz[:, None, :] + offsets
    check(np.min(rings[:, :, 2]) > 0, 'perspective')
    # Exact perspective offset A q / (1 + g^T q), where ||q||=1.
    # Completing the square gives the ellipse centre and shape in pixels.
    A = jac @ basis
    g = basis[:, 2, :, None] / xyz[:, 2, None, None]
    den = 1-g.swapaxes(1, 2) @ g
    check(np.min(den) > 0, 'ellipse bounded')
    origin = uv - (A @ g / den)[..., 0]
    shape = A @ np.linalg.inv(np.eye(2)-g @ g.swapaxes(1, 2)) @ A.swapaxes(1, 2) / den
    duv = project(rings) - origin[:, None, :]
    residual = np.einsum('nki,nij,nkj->nk', duv, np.linalg.inv(shape), duv)-1
    check(np.max(abs(residual)) < 1e-8, 'projected contour')
    print('contour equation residual', np.max(abs(residual)))
    pixel = np.sqrt(np.linalg.eigvalsh(image_cov[MID]))
    check(np.ptp(pixel) < 1e-10, 'central differential circle')
    print('C (m), n, sigmas (mm), image (px)', xyz[MID], normal[MID],
          1000*np.sqrt(vals[MID, 1:]), pixel)
    return xyz, uv, normal, cov, (origin, shape), pixel[0]


def page():
    warnings.filterwarnings('error', 'Glyph .* missing')
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next(f for f in ('Microsoft YaHei', 'Noto Sans SC', 'Noto Sans CJK SC') if f in fonts)
    plt.rcParams.update({'font.family': [font, 'DejaVu Sans'], 'svg.fonttype': 'none',
                         'svg.hashsalt': 'surfel323', 'pdf.fonttype': 42})
    fig = plt.figure(figsize=(W/25.4, H/25.4), dpi=150)
    a = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
    a.axis('off')
    return fig, a


def txt(a, x, y, s, size=7.4, col=INK, bold=False, ha='left'):
    a.text(x, y, s, va='center', ha=ha, color=col, fontsize=size,
           weight='bold' if bold else 'normal', zorder=6)


def line(a, p, q, c=RULE, lw=.65, ls='-', z=1):
    a.plot(*zip(p, q), color=c, lw=lw, ls=ls, solid_capstyle='butt', zorder=z)


def arrow(a, p, q, c=INK, lw=.85):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', color=c, lw=lw,
                                shrinkA=0, shrinkB=0, mutation_scale=8, zorder=4))


def dot(a, p, c=INK, size=1.65):
    a.plot(*p, 'o', ms=size, color=c, mec='none', zorder=5)


def color(z):
    check(4.52 <= z <= 4.60, 'colour scale')
    return RAMP((z-4.52)/.08)


def ellipse(a, p, cov, fill, edge, width):
    lam, vec = np.linalg.eigh(cov)
    a.add_patch(Ellipse(p, *2*np.sqrt(lam), angle=np.degrees(np.arctan2(*vec[::-1, 0])),
                        fc=fill, ec=edge, lw=width, zorder=2))


def view():
    t, b = np.radians([-32, 60])
    c, s = np.cos(t), np.sin(t)
    mat = np.array([[c, s, 0], [-s*np.cos(b), c*np.cos(b), -np.sin(b)]])
    check(np.allclose(mat @ mat.T, np.eye(2)), 'isometry of screen axes')
    return mat


SCALE = .69  # mm on the page per mm of orthographic projection


def oblique(a, xyz, normal, cov):
    txt(a, 3, 20, 'a   左相机坐标系中的面元', 9, bold=True)
    txt(a, 102, 20, '正交斜视，三轴等比例', 7.15, NOTE, ha='right')
    mat = view()
    origin = np.array([.36, -.24, 4.52])
    def at(point):
        return [56, 63] + 1000*SCALE*((point-origin-[.045, .045, .04]) @ mat.T)
    X, Y, Z = np.diag([.09, .09, .08])
    for f in np.linspace(0, 1, 4):
        for e, g in [(X, Y), (Y, X)]:
            start = origin+f*e
            line(a, at(start), at(start+g), '#d6e2e6', .48)
    for f in (0, .5, 1):
        start = origin+f*Z
        line(a, at(start), at(start+Y), RULE, .45, ':')
        line(a, at(start), at(start+X), RULE, .45, ':')
        x, y = at(start+Y)
        txt(a, x-1.4, y, f'{start[2]:.2f}', 6.85, NOTE, ha='right')
    for shift in (X, np.zeros(3)):
        line(a, at(origin+shift), at(origin+shift+Z), RULE, .5, ':')
    for e, g in ((X, Y), (Y, X)):
        line(a, at(origin+e), at(origin+X+Y), NOTE, .65)
        for f in (0, 1):
            p = at(origin+e+f*g)
            label = ('−0.24', '−0.15')[f] if e is X else ('0.36', '0.45')[f]
            txt(a, p[0]+(7 if e is X else -8)*f, p[1]+(1 if f else 3), label, 6.8, NOTE, ha='center')
    for point, label, dx in [(origin+Y+X*.45, 'X (m)', -2), (origin+X+Y*.5, 'Y (m)', 3)]:
        p = at(point)
        txt(a, p[0]+dx, p[1]+4, label, 7.1, NOTE, ha='center')
    arrow(a, at(origin+Y), at(origin+Y+Z), NOTE)
    x, y = at(origin+Y+Z)
    txt(a, x, y-4, 'Z (m)', 7.1, NOTE, True, 'center')
    screen = at(xyz)
    for i, p in enumerate(screen):
        c = color(xyz[i, 2])
        ellipse(a, p, (mat @ cov[i] @ mat.T)*(SCALE*1000)**2, c,
                RED if i == MID else INK, 1.1 if i == MID else .38)
        dot(a, p, RED if i == MID else ('white' if xyz[i, 2] < 4.56 else INK))
        if i == MID:
            arrow(a, p, at(xyz[i]+normal[i]*.010), RED, 1.15)
    txt(a, 3, 114, '中心点黑白仅为辨读。橙圈标出同一面元，箭头为法向。', 7.2, NOTE)


def image_plane(a, xyz, uv, rings):
    txt(a, 110, 20, 'b   回投到左相机像面', 9, bold=True)
    txt(a, 180, 20, '精确透视  /  px', 7.25, NOTE, ha='right')
    def xy(p):
        return np.array([148.5, 57]) + (p-uv[MID])*1.67
    for t in range(-16, 17, 4):
        for h in (0, 1):
            ends = np.array([[t, -18], [t, 18]])[:, ::1 if h == 0 else -1]+uv[MID]
            line(a, *xy(ends), '#dce5ea', .42)
        if t % 8 == 0:
            x, y = xy(uv[MID]+[t, t])
            txt(a, x, 90, str(uv[MID, 0]+t), 6.8, NOTE, ha='center')
            txt(a, 117, y, str(uv[MID, 1]+t), 6.8, NOTE, ha='right')
    for i, (p, origin, shape) in enumerate(zip(uv, *rings)):
        ellipse(a, xy(origin), shape*1.67**2, color(xyz[i, 2]),
                RED if i == MID else INK, 1.15 if i == MID else .38)
        dot(a, xy(p), RED if i == MID else ('white' if xyz[i, 2] < 4.56 else INK))
    txt(a, 148.5, 95, '列 u 向右，行 v 向下', 7.25, NOTE, ha='center')
    for j in range(80):
        a.add_patch(Rectangle((119+j*.73, 101), .93 if j < 79 else .73, 2.7,
                              lw=0, fc=RAMP((j+.5)/80)))
    for j in (0, 20, 40, 60, 80):
        txt(a, 119+j*.73, 107, f'{4.52+j*.001:.2f}', 6.7, NOTE, ha='center')
    txt(a, 148, 114, '两图共用中心轴深 Z（m）', 7.2, NOTE, ha='center')


def close_up(a, xyz, normal, cov, px):
    line(a, (3, 118), (180, 118))
    p = np.array([23, 142])
    mat = view()
    mag = SCALE*6
    vals, vec = np.linalg.eigh(cov*1e6)
    short, long = np.sqrt(vals[1:])
    txt(a, 3, 123, 'c   单个面元的切平面与法向', 8.8, bold=True)
    txt(a, 101, 123, '同 a 视角，椭圆放大 6 倍', 7.1, NOTE, ha='right')
    ellipse(a, p, (mat @ cov @ mat.T)*(mag*1000)**2, '#ffe6cd', RED, 1)
    for v in (vec[:, 1]*short, vec[:, 2]*long):
        r = mag*(mat @ v)
        line(a, p-r, p+r, RED, .75, z=3)
    arrow(a, p, p+5*mag*(mat @ normal), INK, 1.25)
    dot(a, p, RED, 3)
    txt(a, 14, 131, 'n', 8.4, INK, True)
    line(a, (8, 155), (8+mag*2, 155), INK, 1.4)
    txt(a, 18, 155, '2 mm', 7.1)
    txt(a, 41, 131, '面元中心  (u, v) = (1151, 511) px', 7.55, RED, True)
    fmt = lambda v: ', '.join(f'{x:.3f}' for x in v).replace('-', '−')
    txt(a, 41, 137, f'位置  ({fmt(xyz)}) m', 7.3)
    txt(a, 41, 143, f'法向  ({fmt(normal)})', 7.3)
    txt(a, 41, 149, f'切向半轴  {long:.3f}、{short:.3f} mm', 7.3)
    txt(a, 41, 155, '沿法向方差为零，协方差秩为 2。', 7.3, NOTE)
    line(a, (106, 121), (106, 157))
    txt(a, 110, 123, 'd   中心附近的一阶投影', 8.8, bold=True)
    c = np.array([125, 141.5])
    for j in (-1, 0, 1):
        line(a, c+[8*j, -12], c+[8*j, 12])
        line(a, c+[-12, 8*j], c+[12, 8*j])
    ellipse(a, c, np.eye(2)*(px*8)**2, 'none', RED, 1)
    dot(a, c, RED, 3)
    arrow(a, c, c+[px*8, 0], RED)
    txt(a, 125, 155, '网格间距 1 px', 7, NOTE, ha='center')
    txt(a, 141, 133, f'半径  {px:.3f} px', 7.7, RED, True)
    txt(a, 141, 140, '此处椭圆的线性投影为圆。', 7.25)
    txt(a, 141, 146, '1σ 圆外仍有权重。', 7.25)
    txt(a, 141, 152, '核宽不能当作测量误差。', 7.25)
    line(a, (3, 158.5), (180, 158.5))
    txt(a, 3, 162, '中心视差 C 由两灯结果拟合。读数 G 还需将邻面与本射线求交、筛选并加权。轴深是相机前向坐标，不能当作地形高程。', 7.35, bold=True)


def figure(path):
    xyz, uv, normal, cov, rings, px = data(path)
    fig, a = page()
    txt(a, 3, 5.2, '从双灯立体照片到秩二高斯面元地图', 11.6, bold=True)
    txt(a, 180, 5.2, 'NASA Ames POLAR T11   /   A 站   30° + 270°', 7.85, NOTE, True, 'right')
    txt(a, 3, 11.6, '实拍推算   ·   33 × 33 格均有解，每隔 4 格显示一个面元。两图对应同一组 81 个中心，轮廓为核的 1σ 等值线。', 7.65, NOTE)
    line(a, (3, 15), (180, 15))
    oblique(a, xyz, normal, cov)
    image_plane(a, xyz, uv, rings)
    close_up(a, xyz[MID], normal[MID], cov[MID], px)
    return fig


def verify(fig):
    fig.canvas.draw()
    items = [(t.get_text(), t.get_window_extent()) for t in fig.findobj(plt.Text)
             if t.get_visible() and t.get_text()]
    hits = [(a, c) for (a, b), (c, d) in combinations(items, 2) if b.overlaps(d)]
    out = [a for a, b in items if not all(fig.bbox.contains(*p) for p in b.get_points())]
    print('labels', len(items), 'overlaps', hits, 'outside', out)
    check(not hits and not out, 'layout')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='compare PNG and SVG without writing')
    parser.add_argument('cloud', type=Path, help='archived A_464_cloud.npz')
    opts = parser.parse_args()
    fig = figure(opts.cloud)
    verify(fig)
    for ext in ('png', 'svg', 'pdf'):
        local = ext == 'pdf'
        if local and opts.check:
            continue
        dest = (LOCAL if local else HERE) / ('surfel61.'+ext)
        dest.parent.mkdir(parents=True, exist_ok=True)
        buf = BytesIO()
        meta = {'Date': None} if ext == 'svg' else {'CreationDate': None} if local else {}
        fig.savefig(buf, format=ext, dpi=280, metadata=meta)
        raw = buf.getvalue()
        if ext == 'svg':
            check(b'<text ' in raw and b'<image ' not in raw, 'editable vector')
            raw = b"\n".join(b.rstrip() for b in raw.splitlines())+b"\n"
        if opts.check:
            old = dest.read_text(encoding='utf8').encode() if ext == 'svg' else dest.read_bytes()
            check(raw == old, dest.name)
        else:
            dest.write_bytes(raw)
        print(dest.name, len(raw))
    plt.close(fig)


if __name__ == '__main__':
    main()
