"""已知解、缺口、重复、舍入和错误注入。"""
import compare as c
from inputs import require, np
from rounding import render
from scales import area, blocks, losses


def rejected(func, *args):
    try:
        func(*args)
    except ValueError:
        return
    raise AssertionError("未拒绝注入错误")


def checks():
    # 面积均值对任意双线性多项式应等于中心值。
    y,x = np.indices((64,64))
    xp,yp = np.array([[20.,31.1,45.6],[30.,24.5,34.]])
    def poly(u,v):
        return 1+u/4-v/3+u*v/100
    for w in (2,4):
        np.testing.assert_allclose(area(poly(x,y),(xp,yp),w),poly(xp,yp),atol=1e-13,rtol=0)
    z = np.zeros((64,64))
    z[30,23] = np.nan
    require(area(z,(xp,yp),2)[0] == 0 and np.isnan(area(z,(xp,yp),4)[0]), "未正确剔除缺口")
    rejected(area,z,(np.array([0.]),np.array([1.])),2)
    # 线性坡面按尺度改变增量。常数偏置不改变损失，反向保持幅度。
    y,x = np.indices((10,10))
    a = x+2.*y
    for k in (1,2,3,4):
        delta, edges = blocks(np.stack([a,a+43,-a]),k)
        require(edges == ((11-2*k)*(11-k),)*2, "相位数量")
        loss,flat = losses(delta)
        np.testing.assert_allclose(loss[0],0)
        np.testing.assert_allclose(loss[1],3*k)
        np.testing.assert_allclose(flat,1.5*k)
    a = (x+y)%2
    delta,_ = blocks(np.stack([a,np.zeros_like(a)]),3)
    loss,_ = losses(delta)
    np.testing.assert_allclose(loss[0],[1,1/9,1,1/9])
    raster = np.ones((2,4,4))
    raster[:,1,1] = np.nan
    require(blocks(raster,2)[1] == (1,1), "跨过缺测格点")
    # Python 默认的 ties-to-even 与此处的十进制四舍五入可不同。
    require(render(.0125,"0.000") == "0.013" and render(-.0125,"-0.000") == "-0.013","舍入")
    rejected(c.index,[{"key":1}]*2,("key",))
    fake = {n:dict(signature="same",n_valid=3,mae_m=1.) for n in range(675)}
    for key, val in (("signature","wrong"),("n_valid",2),("mae_m",None),("mae_m",np.nan)):
        other = dict(fake)
        other[0] = {**other[0],key:val}
        rejected(c.compare,fake,other)


if __name__ == "__main__":
    checks()
    print("合成反例通过")
