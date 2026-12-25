"""E015 analytic checks. No experiment files or imported data."""
import numpy as np
import pytest

from moment import Stencil, Rejected, MODES, VAR
from camera import lattice, Camera, Controls, PHASE, area_nodes


def test_constant_and_linear_first():
    h=.125
    grid=lattice(h)
    A=np.array([[1.1,.3],[-.2,.85]])
    b=np.array([.6,-.2])
    q=np.array([.14,-.13])*h
    P=grid@A.T
    dP=0*P+b
    st=Stencil(P,dP,q,h)
    expected=np.linalg.solve(A,np.array([q,-b]).T).T
    u,v=grid[...,0],grid[...,1]
    f=st.fit()
    np.testing.assert_allclose(f.apply(np.ones_like(u)),(1.,0.),atol=1.e-11)
    np.testing.assert_allclose(f.apply(u),expected[:,0],atol=1.e-11)
    np.testing.assert_allclose(f.apply(v),expected[:,1],atol=1.e-11)
    assert f.w.min()>0
    x,y=expected[0]
    vx,vy=expected[1]
    for key in ("short","signed","affine","positive"):
        f=st.fit(key)
        np.testing.assert_allclose(f.apply(u*v),(x*y,x*vy+y*vx),atol=3.e-11)
        np.testing.assert_allclose(f.apply(u*u*v),((x*x+VAR*h*h)*y,
                    2*x*vx*y+(x*x+VAR*h*h)*vy),atol=3.e-11)
        np.testing.assert_allclose(f.apply(u**3),(x**3+3*x*VAR*h*h,
                    3*vx*(x*x+VAR*h*h)),atol=3.e-11)


def test_curved_tangent_and_screen_rotation():
    grid=lattice(.25)
    u,v=grid[...,0],grid[...,1]
    dp=np.stack((u*u,v*0),axis=-1)
    base=Stencil(grid,dp,np.zeros(2),.25)
    np.testing.assert_allclose(base.fit("affine").apply(u),(0.,-VAR*.25**2),atol=1.e-11)
    for mode in ("short","positive"):
        np.testing.assert_allclose(base.fit(mode).apply(u),(0.,0.),atol=1.e-11)
    # Motion of the screen frame must not turn into a material response.
    R=np.array([[.8,-.6],[.6,.8]])
    q=np.array([-.065,.02])
    st=Stencil(grid,dp,q,.25)
    rot=Stencil(grid@R,dp@R,q@R,.25)
    for m in MODES:
        f,g=st.fit(m),rot.fit(m)
        a=(u-v**2+np.sin(3*v))
        np.testing.assert_allclose(f.apply(a),g.apply(a),atol=1.e-11)


def test_camera_variation_and_spline():
    h=.25
    g=lattice(h)
    cam=Camera(2,2,2)
    d=1.e-6
    P,dP,J,dJ=cam.project(g)
    a,b=cam.project(g,d),cam.project(g,-d)
    for k in (0,2):
        np.testing.assert_allclose((a[k]-b[k])/(2*d),(dP,dJ)[k//2],atol=2.e-9)
    for phase in PHASE:
        q=cam.project(np.array(phase)*h)[0]
        X,dX,_,_=cam.truth(q,h)
        np.testing.assert_allclose(X,np.array(phase)*h,atol=1.e-13)
        models=Controls(g,(P,dP,J,dJ),h)
        f=dict(models.evaluate(q,X,dX))["spline"]
        V=X[1]**2+VAR*h*h
        np.testing.assert_allclose(f.apply(g[...,0]*g[...,1]**2),
                  [X[0]*V,dX[0]*V+2*X[0]*X[1]*dX[1]],atol=1.e-12)
    assert abs(sum(w for q,w in area_nodes(h))-1)<1.e-14


def test_insufficient_support():
    g=lattice(.125)
    with pytest.raises(Rejected,match="too few"):
        Stencil(g,g,np.zeros(2),.125,mask=np.sum(g*g,axis=-1)==0).fit()
    with pytest.raises(Rejected):
        Stencil(g,g,np.zeros(2),.125,mask=g[...,0]==0).fit()
    with pytest.raises(Rejected,match="outer"):
        Stencil(g,g,np.array([2.,0.]),.125)
