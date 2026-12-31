"""R377 单核提案。小图 CPU 参考实现，左相机米制，灰度 [0,1]，uL-uR 以 px 计。

不读取图像、模型或参考文件。场的八个数组遵循 field.py，允许本模块内的空场。
先在偶行提名并拟合，再按冻结几何集合用奇行作不回流的否决。
"""
from dataclasses import dataclass
from typing import NamedTuple
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from . import field
else:
    import field

CAP = .95
WEAK = .15
EPS = .01
SIZES = (1.5, 2.25, 3.)
METHODS = ('fixed', 'color', 'ncc', 'local4', 'joint', 'guard', 'screen')


class Fit(NamedTuple):
    a: np.ndarray
    b: np.ndarray
    sse: np.ndarray


def triangle(y, x, back, cap=CAP):
    """沿末维拟合 y=x*(b-a*back)。检查三条边和可行内点，退化时边上有解。"""
    y,x,B = np.broadcast_arrays(*[np.asarray(t,float) for t in (y,x,back)])
    if (not x.ndim or not x.shape[-1] or any(not np.isfinite(q).all() for q in (x,y,B))
            or (x < 0).any() or (B < 0).any() or (B > 1.).any()):
        raise ValueError('需要非负可见权和归一背景')
    cap = np.broadcast_to(np.asarray(cap,float), x.shape[:-1])
    if not np.all(np.isfinite(cap) & (cap>=0) & (cap<=1)):
        raise ValueError('不透明度上界')
    def dot(u,v):
        return np.sum(u*v,axis=-1)
    def div(n,d):
        return np.divide(n,d,where=d>0,out=np.zeros_like(n))
    # 将透射足迹尺度收进两个系数，避免极暗射线将法方程一起下溢。
    scale = x.max(-1)
    t = x/np.where(scale>0,scale,1.)[...,None]
    bound = cap*scale
    norm = dot(t,t)
    mean = div(dot(t,t*B),norm)
    offset = div(dot(y,t),norm)
    h = t*(B-mean[...,None])
    aa = -div(dot(h,y),dot(h,h))
    bb = offset + mean*aa
    valid = (aa>=0) & (aa<=bound) & (bb>=0) & (bb<=aa)
    def side(w):
        return np.clip(div(dot(y,w),dot(w,w)),0.,bound)
    black,white = side(-t*B),side(t*(1.-B))
    best = Fit(np.zeros_like(scale),np.zeros_like(scale),dot(y,y))
    for a,b,ok in ((black,0*black,True),(white,white,True),
                   (bound,np.clip(offset+mean*bound,0.,bound),True),(aa,bb,valid)):
        diff = y-t*(b[...,None]-a[...,None]*B)
        err = dot(diff,diff)
        use = ok & ((err < best.sse) | ((err == best.sse) & (a < best.a)))
        best = Fit(*(np.where(use,n,p) for n,p in zip((a,b,err),best)))
    return Fit(div(best.a,scale),div(best.b,scale),best.sse)


def separator(y,x,B,cap,eps=EPS):
    """返回对手被排除的方向余量。正数有证据，非正数不宣告模型成立。"""
    fit = triangle(y,x,B,cap)
    w = y-x*(fit.b[...,None]-fit.a[...,None]*B)
    z = w*x
    support = np.maximum(0.,np.maximum(-(z*B).sum(-1),(z*(1.-B)).sum(-1)))
    return (w*y).sum(-1)-cap*support-eps*np.abs(w).sum(-1)


def _sub(s,mask):
    return {k:v[mask].copy() for k,v in s.items()}


def _geometry(camera, u, v, disparity, size):
    """从 (u,v,d) 协方差反投影，以右手主轴与 wxyz 存为单精度候选。"""
    d = np.asarray(disparity,float)
    s = np.broadcast_to(np.asarray(size,float),d.shape)
    c = camera
    xyz = c.inverse(np.column_stack((np.full(len(d),u),np.full(len(d),v))),d)
    z = xyz[:,2]
    jac = np.zeros((len(d),3,3))
    jac[:,0,0],jac[:,1,1] = z/c.fx,z/c.fy
    jac[:,:,2] = -xyz/d[:,None]
    axes = jac*(s[:,None,None]*np.array([1.,.8,.5]))
    lam,Q = np.linalg.eigh(axes @ axes.transpose(0,2,1))
    if np.any(lam<=0):
        raise ValueError('非正定椭球')
    Q[:,:,2] = np.cross(Q[:,:,0],Q[:,:,1])
    q = Rotation.from_matrix(Q).as_quat()[:,[3,0,1,2]]
    q[q[:,0]<0] *= -1
    return dict(xyz=xyz.astype('f4'),scale=np.sqrt(lam).astype('f4'),quat=q.astype('f4'))


def project(camera,scene):
    """返回每颗核两眼的中心和二维协方差，含 0.30 px² 低通。"""
    n = len(scene['xyz'])
    uv = np.empty((n,2,2))
    cov = np.empty((n,2,2,2))
    if n:
        C = field.covariance(scene['quat'].astype(float),scene['scale'].astype(float))
        for eye in range(2):
            p = scene['xyz'].astype(float)
            p[:,0] -= eye*camera.base
            uv[:,eye] = camera.project(p)
            z = p[:,2]
            J = np.zeros((n,2,3))
            J[:,0,0],J[:,1,1] = camera.fx/z,camera.fy/z
            J[:,:,2] = -p[:,:2]*np.array([camera.fx,camera.fy])/z[:,None]**2
            cov[:,eye] = J @ C @ J.transpose(0,2,1)+.3*np.eye(2)
    return uv,cov


def _stamp(camera,uv,cov):
    yy,xx = np.ogrid[:camera.height,:camera.width]
    dx = xx-uv[...,0,None,None]
    dy = yy-uv[...,1,None,None]
    A = np.linalg.inv(cov)
    e = A[...,0,0,None,None]*dx**2+2*A[...,0,1,None,None]*dx*dy+A[...,1,1,None,None]*dy**2
    return np.exp(-.5*e)


@dataclass
class Layers:
    depths: np.ndarray
    ids: np.ndarray
    prefix: np.ndarray
    trans: np.ndarray
    suffix: np.ndarray

    def order(self,z,uid):
        return int(np.count_nonzero((self.depths<z)|((self.depths==z)&(self.ids<uid))))

    def insert(self,j,g,a,b):
        return self.prefix[j]+self.trans[j]*(self.suffix[j]+g*(b-a*self.suffix[j]))


def layers(camera, scene, background=.2):
    """固定层重排仅做一次。suffix[j] 从透射 1 重新合成第 j 层起的所有层。"""
    if len(scene['xyz']):
        field.validate(scene)
    ix = np.lexsort((scene['id'],scene['xyz'][:,2]))
    shape = (len(ix)+1,2,camera.height,camera.width)
    P,T,B = np.zeros(shape),np.ones(shape),np.empty(shape)
    B[-1] = background
    if not (np.isfinite(B[-1]) & (B[-1]>=0) & (B[-1]<=1)).all():
        raise ValueError('底色')
    uv,cov = project(camera,scene)
    op = _stamp(camera,uv[ix],cov[ix])*scene['alpha'][ix,None,None,None]
    gray = scene['gray'][ix]
    for i in range(len(ix)):
        P[i+1] = P[i]+T[i]*op[i]*gray[i]
        T[i+1] = T[i]*(1.-op[i])
    for i in reversed(range(len(ix))):
        B[i] = op[i]*gray[i]+(1.-op[i])*B[i+1]
    return Layers(scene['xyz'][ix,2],scene['id'][ix],P,T,B)


def render(camera,scene,background=.2):
    return layers(camera,scene,background).suffix[0]


def _ncc(img,u,v,ds):
    """只读偶行原始双目亮度，右图水平线性插值。"""
    y = v+np.arange(-4,5,2)[:,None]
    x = u+np.arange(-4,5)
    xr = x[None,None,:]-ds[:,None,None]
    k = np.floor(xr).astype(int)
    f = xr-k
    right = img[1,y,k]*(1-f)+img[1,y,np.minimum(k+1,img.shape[2]-1)]*f
    left = img[0,y,x]
    left = left-left.mean()
    right -= right.mean(axis=(1,2),keepdims=True)
    denom = np.linalg.norm(left)*np.linalg.norm(right,axis=(1,2))
    return np.divide((right*left).sum((1,2)),denom,
                     out=np.full(len(ds),-np.inf),where=denom>1.e-12)


@dataclass
class Proposal:
    anchor: tuple
    ds: np.ndarray
    sizes: np.ndarray
    corr: np.ndarray
    peaks: tuple
    geometry: dict
    order: np.ndarray
    stamp: np.ndarray
    frozen: Layers
    rest: dict
    next_id: int
    parent: int
    prior: dict
    old_index: int | None
    old_d: float | None
    old_terms: tuple | None
    bg: np.ndarray


def propose(camera, images, scene, *, replace_id=None, background=.2, bounds=(48.,80.)):
    """从偶行推断一条缺失射线和一组多峰实体。小场原型，内存随全图和核数增长。"""
    img = np.asarray(images,float)
    if img.shape!=(2,camera.height,camera.width) or not np.all(np.isfinite(img) & (img>=0) & (img<=1)):
        raise ValueError('照片应为两幅 [0,1] 有限标定灰度')
    n = len(scene['xyz'])
    if n:
        field.validate(scene)
    take = np.ones(n,bool)
    idx = None
    if replace_id is not None:
        target = np.flatnonzero(scene['id']==replace_id)
        if len(target)!=1:
            raise ValueError('缺少待替换身份')
        idx = int(target[0])
        take[idx] = False
    rest = _sub(scene,take)
    prior = _sub(scene,slice(None))
    bg = np.array(background,dtype=float,copy=True)
    frozen = layers(camera,rest,bg)
    dmin,dmax = bounds
    if not (0<dmin<dmax<=camera.width-9 and (dmax-dmin)*2%1==0 and camera.height>=9):
        raise ValueError('视差边界或相机尺寸非法')
    search = np.s_[4:camera.height-4:2,int(np.ceil(dmax))+4:camera.width-4]
    diff = abs(img[0][search]-frozen.suffix[0,0][search])
    y,x = np.unravel_index(diff.argmax(),diff.shape)
    u,v = int(x+np.ceil(dmax)+4),int(4+2*y)
    grid = np.arange(2*(dmax-dmin)+1)*.5+dmin
    score = _ncc(img,u,v,grid)
    peak = (score>0) & (score>np.r_[-np.inf,score[:-1]]) & (score>=np.r_[score[1:],-np.inf])
    peaks = []
    for i in np.argsort(-score,kind='stable'):
        if peak[i] and all(abs(grid[i]-d)>=3 for d in peaks):
            peaks.append(float(grid[i]))
            if len(peaks)==3:
                break
    ds = np.repeat(grid,len(SIZES))
    sizes = np.tile(SIZES,len(grid))
    geo = _geometry(camera,u,v,ds,sizes)
    uid = int(scene['id'].max()+1) if n else 0
    order = np.searchsorted(frozen.depths,geo['xyz'][:,2],side='right')
    stamp = _stamp(camera,*project(camera,geo))
    old_d = old_terms = None
    if idx is not None:
        atom = _sub(scene,slice(idx,idx+1))
        old_d = float(camera.fx*camera.base/float(atom['xyz'][0,2]))
        # 用原始身份计算同深次序，重拟合时不能把原核送往末位。
        j = frozen.order(atom['xyz'][0,2],replace_id)
        old_terms = (_stamp(camera,*project(camera,atom))[0]*frozen.trans[j],frozen.suffix[j])
    return Proposal((u,v),ds,sizes,np.repeat(score,len(SIZES)),tuple(peaks),geo,order,
                    stamp,frozen,rest,uid,-1 if idx is None else int(replace_id),
                    prior,idx,old_d,old_terms,bg)


@dataclass
class Screen:
    """决策最小输入。除候选标签外仅含像平面数组，无三轴、四元数或物方中心。"""
    anchor: tuple
    ds: np.ndarray
    corr: np.ndarray
    empty: np.ndarray
    x: np.ndarray
    back: np.ndarray
    keep: np.ndarray
    old_d: float | None
    old_terms: tuple | None


def screen(p):
    """把已有实体编译为两眼各自的排序和模板，明确同信息二维对照可得什么。"""
    f = p.frozen
    empty = f.suffix[0]
    keep = empty
    if p.old_index is not None:
        i = p.old_index
        alpha = float(p.prior['alpha'][i])
        gray = float(p.prior['gray'][i])
        x,B = p.old_terms
        keep = empty+x*alpha*(gray-B)
    return Screen(p.anchor,p.ds,p.corr,empty,f.trans[p.order]*p.stamp,f.suffix[p.order],
                  keep,p.old_d,p.old_terms)


@dataclass(frozen=True)
class Decision:
    action: str
    reason: str
    index: int
    a: float
    gray: float
    train_sse: float
    empty_sse: float
    keep_sse: float
    refit_sse: float
    max_error: float
    eye_signal: tuple
    worst_margin: float
    unresolved: int
    improvement: float


def _even(x):
    return x[...,::2,:].reshape(*x.shape[:-3],-1)


def _competition(tape,img,proposed,eps):
    """独立奇行对手可逐眼调 a,b。只否决，不回流位移、形状或外观。"""
    y = img[:,1::2]-tape.empty[:,1::2]
    n = len(tape.ds)
    limits = np.where(abs(tape.ds-tape.ds[proposed])>1.,CAP,WEAK)
    margins = []
    for eye in range(2):
        x = tape.x[:,eye,1::2].reshape(n,-1)
        B = tape.back[:,eye,1::2].reshape(n,-1)
        u = y[eye].ravel()
        margin = separator(u,x,B,limits,eps)
        if tape.old_terms is not None:
            a,b = (v[eye,1::2].ravel() for v in tape.old_terms)
            margin = np.r_[margin,separator(u,a,b,CAP,eps)]
        margins.append(margin)
    best = np.maximum(*margins)
    return float(best.min()),int((best <= 1.e-10).sum())


def decide(tape,images,*,method='guard',eps=EPS):
    """只返回一次动作，完整保留失败提名；拒绝后不可套用 index、a、gray。"""
    if method not in METHODS or not np.isfinite(eps) or eps<0:
        raise ValueError('unknown method or invalid tolerance')
    img = np.asarray(images,float)
    if img.shape!=tape.empty.shape or not np.all(np.isfinite(img) & (img>=0) & (img<=1)):
        raise ValueError('invalid observations')
    null = _even(img-tape.empty)
    x,B = map(_even,(tape.x,tape.back))
    empty = float(null@null)
    r = _even(img-tape.keep)
    keep = float(r@r)
    existing = tape.old_terms is not None
    refit = float(triangle(null,*map(_even,tape.old_terms)).sse) if existing else empty
    cost = min(empty,keep,refit)
    if method in ('fixed','color'):
        a = np.full(len(x),.65)
        if method=='fixed':
            u,v = tape.anchor
            b = a*img[0,v,u]
        else:
            den = np.sum(x*x,axis=1)
            rhs = np.sum(x*(null+.65*x*B),axis=1)
            b = np.divide(rhs,den,out=np.zeros_like(rhs),where=den>0).clip(0.,.65)
        sse = np.sum((null-x*(b[:,None]-a[:,None]*B))**2,axis=1)
    else:
        a,b,sse = triangle(null,x,B)
    pool = np.ones(len(sse),bool)
    if method=='local4' and existing:
        pool &= abs(tape.ds-tape.old_d) <= 4.+1.e-5
    if method=='ncc':
        pool &= (tape.corr>0) & (tape.ds==tape.ds[tape.corr.argmax()])
    winner = int(np.argmin(np.where(pool,sse,np.inf)))
    alpha = float(a[winner])
    color = float(b[winner]/alpha) if alpha>0 else 0.
    # 使用将要落盘的数值，无验证集再拟合。
    alpha,color = float(np.float32(alpha)),float(np.float32(color))
    estimate = tape.empty+tape.x[winner]*alpha*(color-tape.back[winner])
    train = float(np.sum(_even(img-estimate)**2))
    error = float(np.max(abs(img-estimate)))
    signal = tuple(np.max(abs(img[:,1::2]-tape.empty[:,1::2]),axis=(1,2)).tolist())
    margin,remaining = 0.,-1
    guarded = method in ('guard','screen')
    if guarded:
        margin,remaining = _competition(tape,img,winner,eps)
    reason = 'accept'
    if not pool.any():
        reason = 'no_nominee'
    elif train >= cost-1.e-12:
        reason = 'null_or_original'
    elif alpha<=WEAK:
        reason = 'too_transparent'
    elif existing and abs(tape.ds[winner]-tape.old_d)<=1.:
        reason = 'old_near'
    elif guarded:
        if (img<=0).any() or (img>=1).any():
            reason = 'saturated'
        elif min(signal)<=eps:
            reason = 'one_eye_null'
        elif error>eps:
            reason = 'outside_envelope'
        elif remaining:
            reason = 'unexcluded'
    action = ('replace' if existing else 'birth') if reason=='accept' else ('keep' if existing else 'reject')
    return Decision(action,reason,winner if pool.any() else -1,alpha,color,train,empty,
                    keep,refit,error,signal,margin,remaining,cost-train)


def writeback(p,decision,*,step=None):
    """新身份附在原序列尾端；替换写 parent，保留与拒绝逐字段不动。"""
    if decision.action in ('reject','keep'):
        return _sub(p.prior,slice(None))
    i = decision.index
    if (not 0<=i<len(p.ds) or not WEAK<decision.a<=CAP or not 0<=decision.gray<=1
            or decision.action != ('replace' if p.old_index is not None else 'birth')):
        raise ValueError('invalid proposal')
    born = int(p.prior['born'].max())+1 if len(p.prior['born']) else 0
    if step is not None:
        if int(step)!=step or step<born:
            raise ValueError('non-monotone generation')
        born = int(step)
    new = {k:v[i:i+1] for k,v in p.geometry.items()}
    new.update(alpha=np.array([decision.a],'f4'),gray=np.array([decision.gray],'f4'),
               id=np.array([p.next_id],np.int64),parent=np.array([p.parent],np.int64),
               born=np.array([born],np.int64))
    out = {k:np.concatenate((p.rest[k],new[k])) for k in field.KEYS}
    field.validate(out)
    return out


def edit(camera,images,scene,*,replace_id=None,background=.2,bounds=(48.,80.),
         method='guard',eps=EPS,step=None):
    """从照片到可导出的场、动作与提名记录。只处理一枚核，不执行训练。"""
    p = propose(camera,images,scene,replace_id=replace_id,background=background,bounds=bounds)
    tape = screen_twin(camera,p) if method=='screen' else screen(p)
    decision = decide(tape,images,method=method,eps=eps)
    return writeback(p,decision,step=step),decision,p


def paired_planes(hw, layers2d, candidates2d, indices, anchor, ds, corr, bg,
                  old_d=None, old=None):
    """等信息的二维对手。只消费二维椭圆、透叠次序和槽标签。

    layers2d 是近到远的中心、屏幕协方差、alpha、gray。indices 是候选插入层号。
    old 若有，含旧层的两张椭圆、峰值、颜色及层号。无需读取物方矩或相机姿态。
    """
    y,x = np.ogrid[:hw[0],:hw[1]]
    def blobs(centers,mat):
        # 用二维显式行列式独立计算，避免调用三维分支的足迹数组。
        A = mat[...,0,0,None,None]
        D = mat[...,1,1,None,None]
        h = mat[...,0,1,None,None]
        dx = x-centers[...,0,None,None]
        dy = y-centers[...,1,None,None]
        return np.exp(-.5*(D*dx*dx-2*h*dx*dy+A*dy*dy)/(A*D-h*h))
    uv,cov,a,c = layers2d
    mass = blobs(uv,cov)*a[:,None,None,None]
    rem = np.broadcast_to(np.asarray(bg,dtype=float),(2,*hw)).copy()
    tail = [rem]
    for j in reversed(range(len(a))):
        rem = rem+mass[j]*(float(c[j])-rem)
        tail.append(rem)
    back = np.stack(tail[::-1])
    T = np.concatenate([np.ones((1,2,*hw)),np.cumprod(1.-mass,axis=0)],axis=0)
    w = blobs(*candidates2d)*T[indices]
    old_terms = None
    keep = rem
    if old is not None:
        center,shape,opacity,gray,slot = old
        wx = T[slot]*blobs(center,shape)
        old_terms = wx,back[slot]
        keep = rem+float(opacity)*wx*(float(gray)-back[slot])
    return Screen(anchor,ds,corr,rem,w,back[indices],keep,old_d,old_terms)


def screen_twin(camera,p):
    """仅在适配处把相同的已投影几何、遮挡顺序交给二维策略。"""
    s = p.rest
    ids = np.lexsort((s['id'],s['xyz'][:,2]))
    uv,cov = project(camera,s)
    core = (uv[ids],cov[ids],s['alpha'][ids],s['gray'][ids])
    old = None
    if p.old_index is not None:
        i = p.old_index
        z = p.prior['xyz'][i,2]
        center,shape = project(camera,_sub(p.prior,slice(i,i+1)))
        old = center[0],shape[0],p.prior['alpha'][i],p.prior['gray'][i],p.frozen.order(z,p.parent)
    return paired_planes((camera.height,camera.width),core,project(camera,p.geometry),p.order,
                         p.anchor,p.ds,p.corr,p.bg,p.old_d,old)
