"""R370 主表之后的接口反证，不增补主表。先提交，后运行。

前景在虚拟相机右眼恰好占据拟动位置、左眼与背景相隔 9 px。故意让它与
照片不符并以单个有效性缺口阻断其移动。检验核级提议是否被后验遮挡撤回。
另一例在周期 6 的纹理上使 +5 和 −1 两种真实对应同像，已知误差反向。
"""
import json
import numpy as np
from experiment import Rig, initial, photos, algo


def check():
    k = Rig(192,96,240.,216.,95.5,47.5,.36)
    uv = np.array([[80.,48.],[89.,48.]])
    model = initial(k,uv,np.array([15.,27.]),[0.,0.],.2,
                    np.array([.65,.6]),np.array([1.,1.25]))
    left,right,vl,vr = photos('plus',k)
    vl[49,90] = False
    grid = np.tile(np.arange(-4.,4.25,.5),(2,1))
    u = algo.relocate(k,model,left,right,valid_left=vl,valid_right=vr,offsets=grid,block=1)
    trial = algo.transport(k,model,np.array([3.,0.]))
    pre = float(u.before[1]['visibility'][0])
    post = float(algo.views(k,trial)[1]['visibility'][0])
    report = dict(right_share_before=pre, right_share_trial=post, proposal=u.proposed_px.tolist(),
                  decision=u.reason.tolist(), moved=u.delta_px.tolist(),
                  guard_hit=bool(pre>=.5>post and u.reason[0]=='post_occluded'))
    # No training API observes which of these two shifts generated the pair.
    y,x = np.mgrid[:k.height,:k.width]
    f = lambda v: .5+.36*np.cos(np.pi*(v%6)/3+.17*y+.4*np.sin(y*.2))
    d0 = 17.
    state = initial(k,uv[:1],np.array([d0]),[0.,0.],.2,np.array([.6]),np.array([1.]))
    a, b1, b2 = f(x), f(x+22), f(x+16)
    np.testing.assert_array_equal(b1,b2)
    result = algo.relocate(k,state,a,b1)
    step = float(result.delta_px[0])
    report.update(period_equal=True,delta=step,reason=str(result.reason[0]),
                  true_plus5_error=abs(step-5),true_minus1_error=abs(step+1))
    return report


if __name__=='__main__':
    print(json.dumps(check(),sort_keys=True,indent=2,allow_nan=False))
