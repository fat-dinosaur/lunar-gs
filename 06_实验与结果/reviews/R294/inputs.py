"""R294 的公开预测前输入。此模块不加载参考、语义标注及 E058。"""
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REC = ROOT / '06_实验与结果/records'
POL = ROOT.parent / 'dec29-polar/local/polar'
LAB = ROOT.parent / 'dec29-lab/local'
TMP = ROOT / 'local/r294'
RAW, FACT = TMP / 'forward', TMP / 'facts'
PAIRS = ('A_30', 'A_270', 'B_30', 'B_270')
START = np.arange(80, 1041, 192)
H, W = 1216, 1936
ROWS = (START[:, None]+16+np.arange(64)).ravel()
INDEX = np.full(H, -1, 'i4')
INDEX[ROWS] = np.arange(len(ROWS))
SIZE = len(ROWS)*W
MODES = 'NWPZGU'
FH = '9f772fe01dcba22b5c5acb1c9a2229905c0a6177a1e7101d817e24ec07b7df0a'
PH = 'cd051b7c8348f65cd32e817e999a22b27f1a94d14030e7d0b9fb8658982a0bf1'


def need(ok, name):
    if not ok:
        raise ValueError(name)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check(path, code):
    need(digest(path) == code, f'SHA-256 differs: {path.name}')


def load(path):
    def distinct(items):
        need(len(items) == len(dict(items)), 'duplicate keys')
        return dict(items)
    return json.loads(path.read_bytes(), object_pairs_hook=distinct)


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True,
                               indent=2)+'\n', encoding='utf8', newline='\n')


def other(key):
    need(key in PAIRS, 'view')
    return ('B' if key.startswith('A') else 'A') + key[1:]


def coordinate(i):
    v, u = np.divmod(i, W)
    return u, ROWS[v]


def gate42():
    check(REC/'E042/predictions.json', FH)
    check(REC/'E042/poses.json', PH)
    for key in PAIRS:
        rec = CAL['views'][key]
        check(POL/f'run/inputs/{key}.npz', rec['input_sha256'])
        check(POL/f'run/predictions/{key}.npz', rec['prediction_sha256'])


CAL = load(REC/'E042/predictions.json')
K = np.array(CAL['K'])
FB = K[0, 0]*CAL['baseline_m']


def project_from(pair):
    """列向量 [x,y,1,d] 左乘，返回目标齐次前三行，第四分量始终是 d。"""
    alt = '270' if pair.endswith('_30') else '30'
    pose = load(REC/'E042/poses.json')['B'][alt]
    m = np.array(pose['transform'])
    need(np.linalg.norm(m @ np.r_[pose['center_in_source_m'], 1] - [0, 0, 0, 1]) < 1e-11, 'pose')
    if pair.startswith('B'):
        m = np.linalg.inv(m)
    return K @ np.column_stack([m[:3, :3] @ np.linalg.inv(K), m[:3, 3]/FB])


def view(key):
    need(key in PAIRS, 'view')
    with np.load(POL/f'run/inputs/{key}.npz') as z:
        need(np.array_equal(z['K'], K) and z['baseline_m'] == CAL['baseline_m'], 'intrinsics')
        images = []
        for name in ['left', 'right']:
            im = np.sqrt(z[name].astype('f4') / 4095.)
            im[~z['valid_'+name]] = np.nan
            images.append(im)
    with np.load(POL/f'run/predictions/{key}.npz') as z:
        d = z['disparity_px']
        need(d.shape == (H, W) and not np.isinf(d).any(), 'shape/finite')
    return *images, d


def zncc(u, v):
    p, q = (x-x.mean(axis=1, keepdims=True) for x in (u, v))
    a = np.sum(p*p, axis=1)
    b = np.sum(q*q, axis=1)
    ok = (a >= 49*.005**2) & (b >= 49*.005**2)
    return np.divide(np.sum(p*q, axis=1), np.sqrt(a*b), out=np.full(len(u), np.nan), where=ok)


DU, DV = (z.ravel() for z in np.meshgrid(range(-3, 4), range(-3, 4)))


def stereo(left, right, x, y, d):
    """整数接收中心，右眼只沿行线性插值。即使插值恰落整数，检查两个邻格。"""
    out = np.full(len(x), np.nan)
    col = x - d
    ids = np.flatnonzero((x >= 3) & (x < W-3) & (y >= 3) & (y < H-3) &
                         (col >= 3) & (col < W-4))
    for lo in range(0, len(ids), 8192):
        i = ids[lo:lo+8192]
        u, v = x[i, None]+DU, y[i, None]+DV
        l = np.floor(col[i]).astype(int)
        r = l[:, None]+DU
        f = (col[i]-l)[:, None]
        a = left[v, u].astype(float)
        b = right[v, r]*(1-f)+right[v, r+1]*f
        out[i] = zncc(a, b)
    return out
