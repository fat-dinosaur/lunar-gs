"""28 个事前指定的人工输入。只调用独立双目渲染器生成观测。"""
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]/'05_算法代码/ellipsoid_gs'))
import field
from independent.naive import render

CAM = field.Rig(128,33,144.,140.,63.5,16.,.45)
H = (96,16,63.5,2.25,.75,.82)
O = (96,16,80,2.25,.60,.35)
F = (110,16,77.5,2.25,.78,.10)
G = (96,16,49,3,.70,.05)
J = (96,16,74,1.5,.45,.32)
C = (87,16,79,3,.72,.86)
ANCHOR = (24,6,55,1.5,.35,.46)
PAIRS = ((96,16,64,1.5,.8,.8),(108,16,64,1.5,.8,.8))


def make(rows, *, eta=0., dtype='f4'):
    """由正向针孔微分方程恢复协方差，SVD 分解，与预测器的反投影实现分开。"""
    n = len(rows)
    c = CAM
    xyz,scale,quat = [],[],[]
    for u,v,d,s,_,_ in rows:
        z = c.fx*c.base/d
        p = np.array([(u-c.cx)*z/c.fx,(v-c.cy)*z/c.fy,z])
        D = np.array([[c.fx,0,c.cx-u],[0,c.fy,c.cy-v],[0,0,-d]])/z
        shape = np.array([[1.,0.,eta],[0.,.64,0.],[eta,0.,.25+2*eta]])
        A = np.linalg.solve(D,np.linalg.cholesky(shape)*s)
        Q,e,_ = np.linalg.svd(A)
        Q[:,2] *= np.sign(np.linalg.det(Q))
        xyz.append(p)
        scale.append(e)
        quat.append(Rotation.from_matrix(Q).as_quat()[[3,0,1,2]])
    state = dict(xyz=np.array(xyz,dtype=dtype),scale=np.array(scale,dtype=dtype),
                 quat=np.array(quat,dtype=dtype),alpha=np.array([k[4] for k in rows],dtype=dtype),
                 gray=np.array([k[5] for k in rows],dtype=dtype),
                 id=np.arange(n,dtype='i8'),parent=np.full(n,-1,'i8'),born=np.zeros(n,'i8'))
    field.validate(state)
    return state


def tag(row,**kwargs):
    keys = 'u v d s a c'.split()
    return tuple(kwargs.get(k,z) for k,z in zip(keys,row,strict=True))


def cases():
    """名称只在调度层使用，不传给提名和判别器。"""
    items = []
    def add(name,visible=(),target=H,old=None,est=None,extra=(),base=.2):
        competition = list(visible)
        fixed = list(est) if est is not None else list(visible)
        obs = make([ANCHOR]+competition+([] if target is None else [target])+list(extra))
        state = make([ANCHOR]+fixed+([] if old is None else [old]))
        im = render(CAM,obs,base)
        if name=='shift':
            im[1,:,1:] = im[1,:,:-1].copy()
            im[1,:,0] = .2
        if name=='exposure':
            im[1] = im[1]*1.08+.01
        if name=='saturation':
            im = np.minimum(1.,2.5*im)
        if name=='threshold':
            im = render(CAM,obs,base,threshold=1/255,stop=1.e-4)
        items.append((name,im,state,len(fixed)+1 if old is not None else None,target))
    for label,layers in [('clear',()),('rear',(G,)),('occlude',(F,)),('stack',(G,F))]:
        add(label,layers)
    for label,layers in [('replace',()),('reorder',(G,F)),('left',(J,)),('clutter',(G,F,C))]:
        add(label,layers,old=O)
    add('small',target=(88,10,52,1.5,.81,.93))
    add('wide',target=(111,22,75,3,.60,.05))
    add('far',target=(103,14,48,2.25,.7,.7))
    add('near',target=(117,18,80,1.5,.65,.86))
    add('already',old=H)
    add('tint',old=tag(H,c=.32))
    add('empty',target=None)
    add('invisible',target=tag(H,c=.2))
    add('weak',target=tag(H,a=.08))
    add('offgrid',target=tag(H,d=63.23))
    add('odd',target=tag(H,v=15))
    add('wrong_front',(F,),est=(tag(F,d=76.5),))
    add('background',base=.24)
    for name in ('shift','exposure','saturation'):
        add(name)
    add('mixed',extra=(tag(H,s=1.5,a=.6,c=.08),))
    add('threshold',(G,F))
    add('paired',(PAIRS[1],),target=PAIRS[0])
    add('swapped',(tag(PAIRS[1],d=76),),target=tag(PAIRS[0],d=52),est=(PAIRS[1],))
    assert len(items)==28 and len(set(k[0] for k in items))==28
    return items
