"""Data packaging for a local file, never a public web asset."""
import base64
import hashlib
import json
from pathlib import Path

import numpy as np
from matplotlib.colors import to_rgb
from source395 import F, CX, CY, DELTA, FB, SITES, CREDIT, PUB, require
from render395 import scene, B, RAMP
from poster import DEPTH

HERE = Path(__file__).parent


def bytes64(a):
    return base64.b64encode(a.tobytes()).decode('ascii')


def number(v):
    return float(v) if np.isfinite(v) else None


def patches(d, i):
    rows=[]
    groups,center,span,lim=scene(d,i)
    y,x=divmod(i,512)
    r,c=y+34,x+1184
    ids=[o['id'] for o in groups['nearest0']]
    points=[]
    for j in ids:
        rr,cc=divmod(j,512)
        layers=[d['ref'], *[d['pred'][name] for name in
                       ('sparse','nearest','linear','nearest0','nearest60','row60')]]
        values=[number(z.flat[j]) for z in layers]
        gap=[number(z.flat[j+4]-z.flat[j]) if cc<508 else None for z in layers]
        pos=[cc+1184,rr+802]
        right=[None if z is None else pos[0]+DELTA-FB/z for z in values]
        points.append(dict(uv=pos,z=values,right=right,gap=gap,
                           alpha=[float(z.flat[j]) for z in d['alpha'].values()]))
    rightpos=[v for p in points for v in [p['right'][k] for k in (0,3,4)] if v is not None]
    for eye,col in enumerate([c,(min(rightpos)+max(rightpos))/2]):
        u=int(np.clip(round(col)-192,0,2880-384))
        v=int(np.clip(r-48,0,432-96))
        rows.append(dict(x=u,y=v+768,data=bytes64(d['gray'][eye,v:v+96,u:u+384])))
    out={}
    for stage,group in groups.items():
        out[stage]=[dict(**{k:o[k] for k in ('id','q','uv','xyz','gray','donor','alpha','z')},
                         p=o['p'].tolist(),LT=o['L'].T.tolist(),
                         Q=np.linalg.inv(o['L']@o['L'].T).tolist()) for o in group]
    return dict(points=points,photos=rows,scene=out,span=float(span),lim=lim,
                offset=(B.T@np.r_[center,0.]).tolist())


def overview(data):
    # Millimetres in the calibrated left frame. No meshing across holes.
    v,u=np.mgrid[2:384:4,2:512:4]
    result={}
    for k,a in {'ref':data['ref'],**data['pred']}.items():
        if k not in ('ref','sparse','nearest','linear','nearest0','nearest60','row60'):
            continue
        z=a[v,u]
        p=np.stack([(u+1184-CX)*z/F,(v+34-CY)*z/F,z],axis=-1).reshape(-1,3)
        result[k]=bytes64(p[np.isfinite(p[:,2])].astype('<f4'))
    return result


def build(data):
    pack=dict(groups=[patches(data,i) for i in data['sites']],sites=SITES,colors=RAMP.tolist(),
              credit=CREDIT,world=overview(data),ramp=[[round(255*x) for x in to_rgb(c)] for c in DEPTH])
    engine=(PUB/'R379/near.html.in').read_text('utf8')
    require(hashlib.sha256(engine.encode()).hexdigest()=='36c875500a44dc09dbc4d25a66dfc6952f2052880661ba296f7d734e554f97d0',
            'R379 viewer revision')
    # Use only the CPU first-intersection loop, its basis and normal shading.
    logic=engine[engine.index('const dot='):engine.index(" const unit=[50,20,10")]
    template=(HERE/'viewer.html.in').read_text('utf8')
    return template.replace('__PAINT__',logic).replace('__DATA__',json.dumps(pack,
        ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<','\\u003c')).encode()
