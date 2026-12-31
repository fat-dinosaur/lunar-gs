"""E074 · 两次封存与一次独立于插桩的无参考重跑。只读开发照片和冻结的 zer。"""
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import time
from types import CodeType

for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','OMP_THREAD_LIMIT'):
    os.environ[name] = '1'

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EX = ROOT/'06_实验与结果'
REV = EX/'reviews'
ME = REV/'R364'
REC = EX/'records'
PROTO = EX/'protocols'
sys.path[:0] = [str(HERE),str(REV/'R358')]
import match74 as match
import pilot

SHAPE = pilot.SHAPE
PURE = ('photo_zero','photo_simple')
COMMON = ('zero','photo','depth','field','ablation')
FROZEN = {'settings.json':'settings.json','final.npz':'adaptive/final.npz',
          'final_view.npz':'adaptive/final_view.npz'}
OLD = {'photo_zero':'photo_zero','photo_simple':'photo_simple','zero':'common_zero',
       'photo':'common_photo','depth':'common_simple'}
sha, load = pilot.sha, pilot.load


def check(ok, why):
    if not ok:
        raise ValueError(why)


def save(path, obj):
    with path.open('x',encoding='utf8',newline='\n') as f:
        json.dump(obj,f,allow_nan=False,ensure_ascii=False,sort_keys=True,indent=1)
        f.write('\n')


def signature(**data):
    buf = io.BytesIO()
    np.savez(buf, **data)
    return hashlib.sha256(buf.getbuffer()).hexdigest()


def sources(full):
    paths = [Path(__file__).resolve(), HERE/'match74.py', ME/'PLAN.md', ME/'test74.py',
             REC/'E073/starts.json', PROTO/'E074.json', PROTO/'E074_冻结场配对.md',
             *(REV/'R358'/k for k in ('PLAN.md','LOCK.md','pilot.py','receipt.json'))]
    if full:
        paths.extend([ME/'photo.json', ME/'audit74.py', HERE/'lift74.py',
                      REC/'E073/predictions.json', PROTO/'E073_重锁.md',
                      *(REV/'R357'/k for k in ('PLAN.md','audit.py','results.json'))])
    return {p.relative_to(ROOT).as_posix():sha(p) for p in paths}


def frozen_reference(full):
    old = load(REV/'R358/receipt.json')
    check(cv2.__version__==old['opencv'] and np.__version__==old['numpy'], 'R358 runtime')
    for name,h in old['code'].items():
        check(sha((HERE if name=='match74.py' else REV/'R358')/name)==h, 'R358 source '+name)
    if full:
        check(sha(HERE/'lift74.py')=='bf71908dd74e7b9d6f78f9aebcc92cd044e55265713d46eb8a3a99ffa4413591',
              'R357 source')
    return old


def selected(shape):
    mask = np.zeros(shape, bool)
    mask.flat[np.random.Generator(np.random.PCG64(364)).choice(mask.size,256,replace=False)] = True
    return mask


class Capture:
    """观察原函数返回帧，不替换、重写或近似原匹配器。未尝试的槽填 NaN/False。"""
    patch = match._patches.__code__
    sample = next(c for c in patch.co_consts if isinstance(c,CodeType) and c.co_name=='sample')

    def __init__(self, p):
        shape = p.usable.shape
        self.trace = {k:np.full(shape,np.nan) for k in ('mid','estimate','score')}
        self.trace['peak'] = np.zeros(shape,bool)
        self.mask = selected(shape[:2])
        self.taps = []
        self.calls = 0

    def __call__(self, frame, event, value):
        if event!='return':
            return
        code = frame.f_code
        if code is self.sample:
            f = frame.f_back.f_locals
            pos = self.mask[f['y'],f['x']]
            data = frame.f_locals
            self.taps.append((data['coord'][pos],data['right'][pos]))
        elif code is self.patch:
            f = frame.f_locals
            y,x = f['y'],f['x']
            slot = frame.f_back.f_locals['slot']
            idx = y,x,slot
            check(len(self.taps)==4 and np.isnan(self.trace['mid'][idx]).all(), 'duplicate attempt')
            for key,a in zip(('mid','peak','estimate','score'),value,strict=True):
                self.trace[key][idx] = a
            pos = self.mask[y,x]
            if pos.any():
                self.parts.append((y[pos],x[pos],np.full(pos.sum(),slot,np.int8),
                                   *(np.stack(v,axis=1) for v in zip(*self.taps,strict=True))))
            self.calls += len(y)
            self.taps.clear()

    def run(self, p, slopes):
        check(sys.getprofile() is None, 'active profiler')
        self.parts = []
        sys.setprofile(self)
        try:
            result = match.match(p,slopes,details=True)
        finally:
            sys.setprofile(None)
        check(self.calls==int(p.usable.sum()) and not self.taps and
              np.array_equal(np.isfinite(self.trace['mid']),p.usable), 'attempt mask')
        samples = {k:np.concatenate(a) for k,a in zip(('y','x','slot','xr','right'),
                                                       zip(*self.parts,strict=True),strict=True)}
        check(len(samples['x'])==int(p.usable[self.mask].sum()), 'sample slots')
        return result,self.trace,samples


def fallback(p,r):
    raw = p.candidates[...,0]
    src = np.where(np.isfinite(raw),0,np.where(np.isfinite(p.candidates[...,1]),1,4))
    accepted = r.winner>=0
    fb = np.where(~accepted & np.isfinite(p.backup),src,-1).astype('i1')
    check(np.array_equal(accepted,r.reason==0) and not r.counts['lost'], 'winner status')
    y,x = np.where(fb>=0)
    check(np.array_equal(p.candidates[y,x,fb[y,x]],r.disparity[y,x]) and
          np.array_equal(p.backup[~accepted],r.disparity[~accepted],equal_nan=True),'backup lineage')
    y,x = np.where(accepted)
    ix = y,x,r.winner[y,x]
    check(p.usable[ix].all() and (np.abs(r.disparity[y,x]-p.candidates[ix])<=.5).all(),
          'winner outside slot')
    return fb


class Run:
    def __init__(self, root, check_only=False):
        self.root = root
        self.replay = check_only
        self.seconds = {}
        self.counts = {}
        self.artifacts = {}
        self.old = frozen_reference(False)

    def timed(self, name, fn, *args, **kwargs):
        start = time.perf_counter()
        result = fn(*args,**kwargs)
        self.seconds[name] = round(time.perf_counter()-start,6)
        print(name,self.seconds[name],file=sys.stderr,flush=True)
        return result

    def store(self, tag, **data):
        path = self.root/(tag+'.npz')
        start = time.perf_counter()
        if self.replay:
            check(sha(path)==signature(**data), 'replay '+tag)
        else:
            with path.open('xb') as f:
                np.savez(f,**data)
        self.artifacts[path.name] = sha(path)
        self.seconds['io_'+tag] = round(time.perf_counter()-start,6)

    def legacy(self, key, **arrays):
        check(signature(**arrays)==self.old['files'][key+'.npz'], 'R358 discrepancy '+key)

    def arm(self, tag, p, s):
        if self.replay:
            r = self.timed('match_'+tag,match.match,p,s,details=True)
        else:
            r,trace,taps = self.timed('match_'+tag,Capture(p).run,p,s)
            self.store(tag+'_trace',**trace)
            self.store(tag+'_samples',**taps)
        common = dict(d=r.disparity,winner=r.winner,reason=r.reason,zeroed=r.zeroed)
        if tag in OLD:
            self.legacy(OLD[tag],**common)
            check(r.counts==self.old['counts'][OLD[tag]], 'R358 counts '+tag)
        fb = fallback(p,r)
        # 保留与 match._array 相同的运算类型，R357 的 float32 斜率可精确上转。
        slopes = np.zeros((*p.left.shape,2)) if s is None else np.asarray(s,dtype=np.float64)
        self.store(tag,**common,slopes=slopes,fallback=fb)
        slots = p.usable.sum((0,1)).tolist()
        check(slots==r.counts['slots'] and r.counts['samples']==196*sum(slots), 'trial budget')
        self.counts[tag] = dict(**r.counts,
             fallback={str(i):int((fb==i).sum()) for i in (0,1,4)},
             refined=int(((r.winner>=0) & (r.disparity!=np.take_along_axis(
                 p.candidates,r.winner.clip(0)[...,None],axis=2)[...,0])).sum()))

    def photo(self, image):
        inputs,fb = self.timed('read_photo',pilot.photo_pair,image)
        check(fb==self.old['fb_px_m'] and sha(image)==self.old['photo'], 'photo identity')
        p = self.timed('crop_stereo_and_peaks',match.photo_candidates,*inputs)
        raw = p.candidates[...,0]
        s = self.timed('simple_photo',match.robust_slopes,raw)
        self.legacy('original',d=raw)
        self.legacy('photo_candidates',bank=p.candidates,usable=p.usable,slopes=s)
        self.store('original',d=raw)
        self.store('photo_bank',bank=p.candidates,usable=p.usable,backup=p.backup)
        self.arm('photo_zero',p,None)
        self.arm('photo_simple',p,s)
        return p,s,fb

    def reload_photo(self, image):
        (a,b,l,r),fb = pilot.photo_pair(image)
        a,b = a.astype(float), b.astype(float)
        a[~l] = 0.
        b[~r] = 0.
        with np.load(self.root/'photo_bank.npz',allow_pickle=False) as f:
            p = match.Problem(a,b,l,r,f['bank'],f['usable'],f['backup'])
        with np.load(self.root/'photo_simple.npz',allow_pickle=False) as f:
            return p,f['slopes'],fb

    def field(self, image, zer, p, s, fb):
        import lift74
        sys.path.insert(0,str(REV/'R357'))
        from audit import sealed, fingerprint
        frozen_reference(True)
        camera, field, view, hashes = self.timed('check_zer',sealed,zer)
        old = load(REV/'R357/results.json')
        check(hashes==old['source'] and lift74.PARAMETERS==old['parameters'], 'frozen inputs')
        with np.load(image,allow_pickle=False) as f:
            K = f['K']
            physical = dict(fx=float(K[0,0]),fy=float(K[1,1]),cx=float(K[0,2])-326,
                            cy=float(K[1,2])-408,base=float(f['baseline_m']))
        check(all(camera[k]==v for k,v in physical.items()) and camera['fx']*camera['base']==fb,
              'camera mismatch')
        if not self.replay:
            copy = self.root/'field_input'
            copy.mkdir()
            for k,path in FROZEN.items():
                with (zer/path).open('rb') as src, (copy/k).open('xb') as dst:
                    shutil.copyfileobj(src,dst)
                check(sha(copy/k)==hashes[k], 'copy')
                self.artifacts['field_input/'+k] = hashes[k]

        d = self.timed('raster',pilot.frozen,view,fb)
        common = self.timed('append',match.with_field,p,d)
        check(np.array_equal(common.candidates[...,:4],p.candidates,equal_nan=True) and
              np.array_equal(common.usable[...,:4],p.usable), 'photo prefix')
        depth = self.timed('simple_depth',match.robust_slopes,d)
        self.legacy('field',d=d,usable=common.usable[...,4],slopes=depth)
        maps = self.timed('lift_both',lift74.lift,field,camera)
        slopes = {k:fingerprint(v) for k,v in maps.items()}
        check(slopes==old['map_sha256_le_f32'], 'R357 maps')
        check(np.array_equal(np.isfinite(maps['volume']),np.isfinite(maps['ablation'])),
              'different lift masks')
        self.store('zer',d=d)
        self.store('common_bank',bank=common.candidates,usable=common.usable,backup=common.backup)
        for name,proposal in zip(COMMON,(None,s,depth,maps['volume'],maps['ablation']),strict=True):
            self.arm(name,common,proposal)
        check(sealed(zer)[-1]==hashes, 'source drift')
        return dict(source=hashes,map_sha256_le_f32=slopes)

    def contrast(self):
        with np.load(self.root/'field.npz',allow_pickle=False) as a, \
                np.load(self.root/'ablation.npz',allow_pickle=False) as b:
            x,y = a['d'],b['d']
            both = np.isfinite(x)&np.isfinite(y)
            change = both & (x!=y)
            diff = abs(x[change]-y[change])
            switch = a['winner']!=b['winner']
            return dict(total=x.size,both=int(both.sum()),changed=int(change.sum()),
                        field_only=int((np.isfinite(x)&~both).sum()),
                        ablation_only=int((np.isfinite(y)&~both).sum()),
                        winner_changes=int(switch.sum()), changed_same_winner=int((change&~switch).sum()),
                        changed_abs_px_q50_q95_max=np.percentile(diff,[50,95,100]).tolist() if diff.size else None)


def inventory(root, excluded):
    return {p.relative_to(root).as_posix():sha(p) for p in sorted(root.rglob('*'))
            if p.is_file() and p.name!=excluded}


def finish(run, cfg, start, info, full):
    name = 'predictions.json' if full else 'photo.json'
    check(inventory(run.root,name)==run.artifacts, 'file inventory')
    check(sources(full)==cfg['code'], 'code drift')
    data = dict(config=cfg,files=run.artifacts,counts=run.counts,info=info,seconds=run.seconds,
                peak_mib=pilot.peak_mib(),elapsed_seconds=round(time.perf_counter()-start,6))
    save(run.root/name,data)
    print(name,len(run.artifacts),sha(run.root/name),data['peak_mib'],flush=True)


def parameters(image, full):
    return dict(schema='E074.1',photo=sha(image),shape=list(SHAPE),code=sources(full),
                matcher='R358',proposal='R357' if full else None,seed=364,sample_pixels=256,
                python=sys.version.split()[0],numpy=np.__version__,opencv=cv2.__version__,
                reasons=list(match.REASONS),photo_arms=list(PURE),common_arms=list(COMMON) if full else [])


def photo(image, out):
    start = time.perf_counter()
    out.mkdir(exist_ok=False, parents=True)
    cfg = parameters(image,False)
    run = Run(out)
    _,_,fb = run.photo(image)
    check(sha(image)==cfg['photo'], 'photo drift')
    finish(run,cfg,start,dict(fb_px_m=fb),False)


def field(image, zer, out):
    start = time.perf_counter()
    seal = load(out/'photo.json')
    check(sha(out/'photo.json')==sha(ME/'photo.json') and
          seal['config']==parameters(image,False) and
          inventory(out,'photo.json')==seal['files'], 'need exact public photo seal')
    cfg = parameters(image,True)
    run = Run(out)
    run.artifacts = dict(seal['files'])
    run.artifacts['photo.json'] = sha(out/'photo.json')
    run.counts.update(seal['counts'])
    run.seconds.update(seal['seconds'])
    p,s,fb = run.timed('reload_photo',run.reload_photo,image)
    info = run.field(image,zer,p,s,fb)
    check(sha(image)==cfg['photo'], 'photo drift')
    info.update(fb_px_m=fb,contrast=run.contrast(),photo_peak_mib=seal['peak_mib'],
                photo_elapsed_seconds=seal['elapsed_seconds'])
    finish(run,cfg,start,info,True)


def replay(image, zer, out):
    start = time.perf_counter()
    path = out/'predictions.json'
    check(sha(path)==sha(REC/'E074/predictions.json'), 'public seal')
    seal = load(path)
    check(seal['config']==parameters(image,True) and inventory(out,path.name)==seal['files'], 'replay input')
    run = Run(out,True)
    p,s,fb = run.photo(image)
    run.field(image,zer,p,s,fb)
    expected = {x+'.npz' for x in (*PURE,*COMMON,'original','zer','photo_bank','common_bank')}
    check(run.artifacts.keys()==expected and run.counts==seal['counts'] and
          run.contrast()==seal['info']['contrast'], 'replay mismatch')
    check(sha(image)==seal['config']['photo'] and sources(True)==seal['config']['code'], 'source drift')
    print(json.dumps(dict(manifest=sha(path),exact=sorted(expected),checksums=len(seal['files']),
                          seconds=run.seconds,elapsed_seconds=round(time.perf_counter()-start,6),
                          peak_mib=pilot.peak_mib()),allow_nan=False,sort_keys=True,indent=1))


if __name__=='__main__':
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    modes = {'photo':photo,'field':field,'replay':replay}
    if len(sys.argv)<2 or sys.argv[1] not in modes or len(sys.argv)!=(4 if sys.argv[1]=='photo' else 5):
        raise SystemExit('photo A_30 NEW_DIR | field A_30 ZER RUN | replay A_30 ZER RUN')
    modes[sys.argv[1]](*map(Path,sys.argv[2:]))
