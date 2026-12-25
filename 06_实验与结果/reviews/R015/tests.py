"""无外部数据的负例、符号与相交测试。"""
import camera as c
from camera import np, check
from audit import intersect, stereo, basis


def rejects(f,*args):
    try:
        f(*args)
    except ValueError:
        return
    raise AssertionError("未拒绝非法几何")


def test_all():
    u=np.array([1.,0.,0.])
    v=np.array([0.,1.,0.])
    z=np.array([0.,0.,1.])
    np.testing.assert_allclose(intersect((2*u,-u),1.),u)
    rejects(intersect,(2*u,u),1.)
    rejects(intersect,(2*u,v),1.)
    rejects(stereo,(2*u,-u),(3*u,-u))
    rejects(stereo,(2*u,u),(3*v,-v))
    point,gap,angle=stereo((2*u,-u),(3*v+z,-v))
    np.testing.assert_allclose([gap,angle],[1.,90.])
    np.testing.assert_allclose(point,z/2)
    np.testing.assert_allclose(basis(u),[v,z,u])
    m=object.__new__(c.Model)
    m.options={"base":(8.,.25)}
    check(m.et(-.5)==8 and m.et(0)==8.125 and m.et(c.N-.5)==8+.25*c.N,"半行或边界")
    check(m.et(c.N-1)-m.et(0)==(c.N-1)*.25,"首末中心间隔")


if __name__=="__main__":
    test_all()
    print("R015 合成检查通过")
