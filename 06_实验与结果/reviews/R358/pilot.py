"""R358 只生成全图预测和无标签清单。实拍输入为照片包、冻结左眼视图包。"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REC = ROOT/'06_实验与结果/records/E073'
sys.path.insert(0,str(ROOT/'05_算法代码/ellipsoid_gs'))
import match74 as m

SHAPE = (385,1281)
CROP = np.s_[408:793,326:1607]


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def peak_mib():
    """进程历史工作集峰值，仅用于资源记录。"""
    if sys.platform == 'win32':
        import ctypes as ct
        from ctypes import wintypes as wt
        class Info(ct.Structure):
            _fields_ = [('size',wt.DWORD),('faults',wt.DWORD),('peak',ct.c_size_t),
                        ('rest',ct.c_size_t*7)]
        info = Info()
        info.size = ct.sizeof(info)
        get = ct.windll.kernel32.GetCurrentProcess
        get.restype = wt.HANDLE
        measure = ct.windll.psapi.GetProcessMemoryInfo
        measure.argtypes = (wt.HANDLE,ct.POINTER(Info),wt.DWORD)
        if measure(get(),ct.byref(info),info.size):
            return round(info.peak/2**20,2)
        return None
    return None


def photo_pair(path):
    """只读 E073 指纹的左右照片、有效性、标定。只在原裁片上作图像运算。"""
    expected = load(REC/'starts.json')['source']
    if sha(path) != expected:
        raise ValueError('A_30 输入指纹不符')
    with np.load(path,allow_pickle=False) as f:
        fb = float(f['K'][0,0])*float(f['baseline_m'])
        images = [np.sqrt(f[k][CROP].astype(np.float32)/4095.) for k in ('left','right')]
        masks = [f[k][CROP].copy() for k in ('valid_left','valid_right')]
    if any(a.shape != SHAPE for a in images+masks):
        raise ValueError('裁片尺寸不符')
    return (*images,*masks), fb


def frozen(path,fb):
    expected = load(REC/'predictions.json')['files']['zer/adaptive/final_view.npz']
    if sha(path) != expected:
        raise ValueError('冻结左图指纹不符')
    with np.load(path,allow_pickle=False) as f:
        d = m.field_disparity(f['z'],fb,f['alpha'])
    if d.shape != SHAPE:
        raise ValueError('场尺寸不符')
    return d


def run(image, view, dest):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    dest.mkdir(parents=True,exist_ok=False)
    files,counts,times = {},{},{}
    def keep(tag,**data):
        path = dest/(tag+'.npz')
        with path.open('xb') as f:
            np.savez(f,**data)
        files[path.name] = sha(path)

    def timed(tag,func,*args,**kwargs):
        before = perf_counter()
        result = func(*args,**kwargs)
        times[tag] = round(perf_counter()-before,3)
        print(tag,'done',flush=True)
        return result

    def arm(tag,bank,slopes):
        result = timed(tag,m.match,bank,slopes,details=True)
        keep(tag,d=result.disparity,winner=result.winner,reason=result.reason,zeroed=result.zeroed)
        counts[tag] = result.counts

    inputs,fb = photo_pair(image)
    p = timed('absolute',m.photo_candidates,*inputs)
    d0 = p.candidates[...,0]
    s0 = timed('photo_gradient',m.robust_slopes,d0)
    keep('photo_candidates',bank=p.candidates,usable=p.usable,slopes=s0)
    keep('original',d=d0)
    arm('photo_zero',p,None)
    arm('photo_simple',p,s0)
    # 只有前面纯照片支路全部写完才接触冻结场。
    d1 = frozen(view,fb)
    common = timed('append',m.with_field,p,d1)
    s1 = timed('field_gradient',m.robust_slopes,d1)
    keep('field',d=d1,usable=common.usable[...,4],slopes=s1)
    arm('common_zero',common,None)
    arm('common_photo',common,s0)
    arm('common_simple',common,s1)
    gates = dict(photo_equal=counts['photo_zero']['slots']==counts['photo_simple']['slots'],
                 common_equal=counts['common_zero']['slots']==counts['common_photo']['slots']==counts['common_simple']['slots'],
                 retained=all(v['lost']==0 for v in counts.values()))
    summary = dict(schema='R358.1',shape=list(SHAPE),fb_px_m=fb,photo=sha(image),view=sha(view),
                   numpy=np.__version__,opencv=cv2.__version__,code={p.name:sha(p) for p in
                   [Path(m.__file__),HERE/'pilot.py',HERE/'PLAN.md',HERE/'LOCK.md']},
                   files=files,counts=counts,gates=gates,seconds=times,peak_mib=peak_mib())
    with (dest/'receipt.json').open('x',encoding='utf8',newline='\n') as f:
        json.dump(summary,f,indent=2,sort_keys=True,allow_nan=False)
        f.write('\n')
    print('receipt',sha(dest/'receipt.json'))


def check(dest):
    """只读重载全图文件，核对存证、计数和原解保留。"""
    doc = load(dest/'receipt.json')
    if set(doc['files']) != {x.name for x in dest.glob('*.npz')}:
        raise ValueError('预测集合改变')
    for name,h in doc['files'].items():
        if sha(dest/name) != h:
            raise ValueError('预测文件改变')
    with np.load(dest/'original.npz',allow_pickle=False) as f:
        raw = f['d']
    with np.load(dest/'photo_candidates.npz',allow_pickle=False) as f:
        bank = f['bank']
        slots = f['usable'].sum((0,1)).tolist()
        np.testing.assert_array_equal(raw,bank[...,0])
    with np.load(dest/'field.npz',allow_pickle=False) as f:
        common = slots+[int(f['usable'].sum())]
    for name,c in doc['counts'].items():
        expected = common if name.startswith('common') else slots
        if c['samples'] != sum(expected)*196 or c['slots'] != expected:
            raise ValueError('预算不符')
        with np.load(dest/(name+'.npz'),allow_pickle=False) as f:
            d,win,zero,reason = (f[k] for k in ('d','winner','zeroed','reason'))
            if any(v.shape != SHAPE for v in (raw,d,win,zero,reason)):
                raise ValueError('形状不符')
            good = np.isfinite(d)
            if np.any(np.isfinite(raw) & ~good) or np.any(good & (d <= 0)) or np.isinf(d).any():
                raise ValueError('视差缺口或范围错误')
            same = np.isfinite(raw) & (win == -1)
            np.testing.assert_array_equal(d[same],raw[same])
            np.testing.assert_array_equal(win >= 0,reason == 0)
            if (good.sum()!=c['answered'] or zero.sum()!=c['zeroed'] or
                    {k:int((reason==i).sum()) for i,k in enumerate(m.REASONS)}!=c['reasons']):
                raise ValueError('计数不符')
    print('verified',len(doc['files']),'files',doc['gates'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='cmd',required=True)
    predict = sub.add_parser('predict')
    for name in ('image','view','dest'):
        predict.add_argument(name,type=Path)
    sub.add_parser('check').add_argument('dest',type=Path)
    args = parser.parse_args()
    if args.cmd == 'predict':
        run(args.image,args.view,args.dest)
    else:
        check(args.dest)
