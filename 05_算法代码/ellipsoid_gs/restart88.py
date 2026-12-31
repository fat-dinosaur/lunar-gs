"""R408. Read-only checks on a specific sealed pair of restarts. No reference or renderer."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_THREAD_LIMIT'):
    os.environ[name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

from pathlib import Path
import hashlib
import json
import random
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
REV = HERE.parents[1]/'06_实验与结果/reviews'
PRE = REV/'R403'
PIN = 'bc5ed7d485be5f9e89c89b4ca971ffd1d8ab7cd91e49f50301a11efc0bf78afa'
INIT = 'ef03c11e48a471c1dfee34cd6330e00ba102fdb0a32ed36041cc35d812a160fe'
BASE = ('group','classic','row','pin','free','photo')
JOBS = BASE+('freeze','gray','mean','double','mix')
PARAM = ('p','q','s','a','c')
META = ('id','parent','born')
N = 196608
RATE = [.035,.006,.018,.04,.035]
def need(ok,name):
    if not ok:
        raise ValueError(name)


def sha(f):
    with f.open('rb') as h:
        return hashlib.file_digest(h,'sha256').hexdigest()


def load(p):
    return json.loads(p.read_text('utf8'))


def save(p,d):
    with p.open('x',encoding='utf8',newline='\n') as f:
        json.dump(d,f,allow_nan=False,ensure_ascii=False,indent=1,default=lambda x:x.item())
        f.write('\n')


def data(p,keys=None):
    with np.load(p,allow_pickle=False) as f:
        return {k:f[k] for k in (keys or f.files)}


def origin(job):
    return job if job in BASE else 'group'


def where(root,job):
    return [root/('b'+str(b))/job for b in range(2)]


def contract(root):
    need(root.name=='R403' and sha(root/'predictions.json')==sha(PRE/'predictions.json')==PIN and
         sha(root/'ready.json')==sha(PRE/'ready.json')==INIT,'original source')
    m = load(root/'predictions.json')
    r = load(root/'ready.json')
    need(m['ready']==INIT and r['files'].items()<=m['files'].items() and len(m['files'])==248,'inventory')
    need(r['source']=='6263a3d56b4f9e42a585bdf4f83dc3b8f30f000ba7da32e9bf2b0bd747f7f51d'
         and r['lock']=='6b7113314a9f753b7c815304d6bacfaa439cc09ee65012f6971cccd564c93f8c'
         and r['seed']==78 and r['steps']==60 and r['rates']==RATE,'run metadata')
    return m,r


def camera(root):
    k = load(root/'camera.json')['camera']
    need((k['height'],k['width'])==(432,2880) and k['fx']==k['fy']==4161.221 and k['base']==.176252
         and abs(k['right_cx']-k['cx']-209.059)<1.e-8,'lens')
    return k


def masks(root):
    d = data(root/'native.npz',('loss','old'))
    m,o = d['loss'],d['old']
    for a in (m,o):
        need(a.shape==(2,432,2880) and a.dtype==bool,'domain')
    expected = np.zeros_like(m)
    expected[0,34:418,1184:1696] = expected[1,34:418,18:1905] = True
    need(np.array_equal(expected,m) and not (o&~m).any() and
         list(o.sum((1,2)))==[50836,47823],'O/H')
    return m,o


def fixed(root,out):
    t = time.perf_counter()
    m,r = contract(root)
    out.mkdir(exist_ok=False,parents=True)
    programs = {f.name:sha(f) for f in [*(HERE/n for n in ('refine82.py','refine82_io.py',
        'refine82_run.py','refine82_check.py','stereo78.py','stereo78_read.py','field.py')),
        *(PRE/n for n in ('PLAN.md','FREEZE.md','synthetic.py','synthetic.json','metrics.py')),
        HERE.parent/'stereo_gs/render41.py',HERE.parent/'official_probe/evidence.json',
        REV/'R387/evidence.py',REV/'R384/support.json']}
    need(programs==r['programs'],'source files')
    checked = 0
    skipped = 0
    size = 0
    roles = set(BASE)|{'old','open','strict','no_anchor','plane'}
    endpoints = {name+'.npz' for name in ('initial','initial_params','initial_left','initial_right','seed')}
    terminal = {'complete.json','states.npy','history.npz','adam.npz',
                'final.npz','final_params.npz','final_left.npz','final_right.npz'}
    for key,h in m['files'].items():
        a = key.split('/')
        if key=='peaks.npz' or (len(a)==2 and a[0] in roles and a[1]=='direct.npz'):
            skipped += 1
            continue
        need(key in ('b0.json','b1.json','ready.json','native.npz','camera.json') or
             (len(a)==2 and a[0] in roles and a[1] in endpoints) or
             (len(a)==3 and a[0] in ('b0','b1') and a[1] in JOBS and a[2] in terminal),'scope')
        f = root/key
        need(f.resolve()==f and sha(f)==h,'sealed file '+key)
        checked += 1
        size += f.stat().st_size
    need(checked==236 and skipped==12,'file count')
    k = camera(root)
    loss,old = masks(root)
    for i in (0,1):
        order = list(JOBS)
        random.Random(82000+i).shuffle(order)
        doc = load(root/f'b{i}.json')
        need(order==r['orders'][i]==doc['order'],'sequence')
        for job in JOBS:
            folder = root/f'b{i}'/job
            meta = load(folder/'complete.json')
            need(m['runs'][f'b{i}/'+job]==doc['runs'][job]==sha(folder/'complete.json') and
                 meta['name']==job and meta['origin']==origin(job) and meta['steps']==60 and
                 meta['method']==('base' if job in BASE else job) and meta['seed']==78 and
                 meta['start']==r['files'][origin(job)+'/initial_params.npz'],'restart')
    for job in BASE:
        tags = data(root/job/'initial.npz',META)
        idx = tags['id']
        need(np.array_equal(np.sort(idx),np.arange(N)) and (tags['parent']==-1).all()
             and np.array_equal(tags['born'],(~old[0,34:418,1184:1696]).ravel()[idx]),'identity')
        for path in [root/job/'seed.npz',root/job/'initial_params.npz'] + [
                f/name for j in JOBS if origin(j)==job for f in where(root,j)
                for name in ('final.npz','final_params.npz')]:
            a = data(path,META)
            need(all(np.array_equal(a[key],tags[key]) for key in META),'end lineage')
    summary = dict(seal=PIN,ready=INIT,programs=len(programs),checked=checked,excluded=skipped,
                   bytes=size,orders=r['orders'],fb=k['fx']*k['base'],loss=loss.sum((1,2)).tolist(),
                   O=old.sum((1,2)).tolist(),seconds=time.perf_counter()-t)
    save(out/'identity.json',summary)
    print(summary,flush=True)


if __name__=='__main__':
    root,out = map(Path,sys.argv[1:3])
    need(out.name=='R408' and root.parent==out.parent,'scope')
    fixed(root,out)
