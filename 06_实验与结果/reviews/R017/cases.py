"""构造测试针对冻结函数的实际输出。观察到的漏洞也作为复现条件。"""
from sources import check,np


class Flat:
    def __init__(self,dh):
        self.grid=self
        self.dh=dh

    def radial(self,e,s):
        return e,s

    def project(self,ray,z,diagnostics=False):
        e,s=ray
        return 95+e/2+self.dh*z,95-s/2+0*z


def twins():
    """16 px 的近周期纹理，64 m 的近等高次峰被 120 m 抑制窗吞掉。"""
    import strips,directions,sweep
    y,x=np.indices((191,191))
    img=(np.sin(2*np.pi*x/16)+.5*np.sin(.39*y)+.45*np.cos(2*np.pi*x/8+.24*y)
         +.002*np.cos(.11*x+.32*y)).astype("f4")
    pair=[Flat(0.),Flat(.25)]
    layers=[strips.Strip(img.copy(),0) for _ in pair]
    hh=np.arange(-96.,97.,16.)
    bb=np.array([0.])
    wide=[a.filtered(1.8,6.) for a in layers]
    raw=directions.evidence(pair,wide,hh,bb,8.,11)
    np.testing.assert_allclose(raw[0],sweep.cube(pair,wide,hh,bb,pitch=8.,half=11))
    scores=directions.reduce(raw,"balanced")[:,0]
    result=directions.ranking(pair,layers,raw,hh,bb,"balanced",fixed_bias=0.)
    rival=max(scores[2],scores[-3])
    # 限定有限条带，使其余高度从图像支持自然退出。走完整的默认高度轴。
    narrow=[strips.Strip(layer.data[6:-6,6:-6],6,6) for layer in layers]
    full=directions.search(pair,narrow,fixed_bias=0.)
    scalar=sweep.search(pair,narrow,fixed_bias=0.)
    return dict(whole_axis=full,intensity_axis=scalar,status=result["status"],peaks=len(result["coarse"]),true_score=scores[6],
                rival_at_64m=rival,actual_difference=scores[6]-rival,
                reported_gap=result["gap"],first=result["first_m"],last=result["last_m"])


def winners():
    import dense,sweep
    levels=dense.LEVELS
    cost=np.full((len(levels),1,6),-.7)
    cost[levels==0,0,:]=.92
    cost[levels==10,0,0]=.92                     # 等高的另一峰，位于排除带内
    cost[levels==2,0,1]=.92                      # 平顶两格
    cost[:,0,2]=np.nan
    cost[0,0,3]=.99                              # 边界峰
    cost[abs(levels)>=12,0,4]=np.nan              # 没有远端竞争者
    cost[levels==12,0,5]=.92                     # 12 m 正好进入竞争集
    z,score,gap=dense.winner(cost)
    check(np.isnan(z[0,2:4]).all() and score[0,2]==-2 and score[0,3]==.99,"缺测或端点")
    check(z[0,0]==0 and z[0,1]==1 and gap[0,0]>1 and gap[0,4]==gap[0,5]==0,"次峰策略变化")
    # 网格单位、分数插值及 e/s 顺序的解析正例。
    curve=1.-.002*(levels[:,None,None]-.6)**2
    fitted=dense.winner(curve)[0].item()
    check(abs(fitted-.6)<1e-10,"高程插值")
    e,s=dense.grid()
    y=2.+.35*e-.25*s
    plane,c=dense.local_plane(y,np.ones_like(y),np.ones_like(y))
    np.testing.assert_allclose(c,[2.,.35,-.25],atol=1e-10)
    np.testing.assert_allclose(plane,y,atol=1e-10)
    # 真实二次面有交叉项，按轴插值无法恢复耦合的二维极值。
    h,b=np.meshgrid(np.arange(-2,3),np.arange(-2,3),indexing="ij")
    x,y=h-.3,b-.25
    surf=1.-.05*(x*x+y*y+1.2*x*y)
    i,j=np.unravel_index(np.argmax(surf),surf.shape)
    a=h[i,j]+sweep.quad(surf[:,j],i,1)
    d=b[i,j]+sweep.quad(surf[i,:],j,1)
    return dict(offsets=[t if np.isfinite(t) else None for t in z[0]],peak=score[0].tolist(),
                gaps=gap[0].tolist(),parabolic_fit=fitted,
                coupled=dict(optimum_m_px=[.6,.125],separable_m_px=[2*a,.5*d],
                             grid_score=surf[i,j],true_max=1.))


def masks():
    import dense,strips,sweep,directions
    rng=np.random.default_rng(17)
    v=rng.normal(size=(1,45,45))
    whole=dense.patch_correlation(v,2*v+3,17)
    check(np.isfinite(whole).sum()==29**2 and np.nanmin(whole)>.999999,"完整窗")
    w=v.copy()
    w[0,22,22]=np.nan
    holes=dense.patch_correlation(v,w,17)
    check(np.isfinite(holes).sum()==29**2-17**2,"空洞窗")
    seq=np.tile(np.arange(9.),(9,1))
    check(sweep.correlation(seq,seq)>.99 and
          np.isneginf(sweep.correlation(np.diff(seq,axis=0),np.diff(seq,axis=0))),"常量导数")
    wide=strips.Strip(v[0],0).filtered(.52,6.)
    holed=strips.Strip(w[0],0).filtered(.52,6.)
    check(np.isfinite(wide.data).sum()==9**2 and not np.isfinite(holed.data).any(),"卷积支持")
    ramp=strips.Strip(np.indices((11,11))[0].astype(float),41,82)
    check(ramp.sample((np.array([85.3]),np.array([44.5])),1.25)[0]==4.75,"行偏置方向")
    # 在此版本的 SciPy 上直接核对整数点与边界的行为。
    ramp.data[4,4]=np.nan
    out=ramp.sample((np.array([85.,92.,92.01]),np.array([44.,51.,51.])))
    blank=strips.Strip(np.full((191,191),np.nan),0)
    empty=directions.search([Flat(0.),Flat(.25)],[blank,blank],fixed_bias=0.)
    check(empty["status"]=="no_overlap","全空仍有峰")
    grid=np.full((9,9),np.nan)
    grid[:2,:2]=8.
    def keep(a):
        return dense.robust_initial(a,np.zeros_like(a),np.ones_like(a),np.ones_like(a))
    corners=keep(grid)
    # 中心周围共有 16 个有效值，9 个 12、7 个 1，真实有效中位数是 12。
    q=np.full((5,5),np.nan)
    q[1:4,1:4]=12.
    q[0,:]=1.
    q[4,:2]=1.
    masked_median=np.nanmedian(q)
    check(np.isfinite(corners[0,0]) and np.isnan(keep(q)[2,2]),"邻域反例变化")
    return dict(full17=int(np.isfinite(whole).sum()),single_hole17=int(np.isfinite(holes).sum()),
                integer_near_hole_finite=bool(np.isfinite(out[0])),
                exact_last_center_finite=bool(np.isfinite(out[1])),beyond_finite=bool(np.isfinite(out[2])),
                empty=empty["status"],corner_unique=4,corner_nearest=16,
                corner_survives=bool(np.isfinite(corners[0,0])),masked_median=masked_median,
                zeroed_median=np.median(np.nan_to_num(q)),center_survives=bool(np.isfinite(keep(q)[2,2])))
