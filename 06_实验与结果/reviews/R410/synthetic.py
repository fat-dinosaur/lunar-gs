"""R410 极长核、首步、反号、尺度反例，纯人工。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"05_算法代码/ellipsoid_gs"))
import refine82_io as io
import stable90 as st
from refine82_io import api, np, torch, need

k = api.Stereo(96, 80, 200., 200., 48., 40., .15, 50.)
q = np.array([[1., 0., 0., 0.]], "f4")
src = dict(xyz=np.array([[0., 0., 40.]], "f4"), quat=q,
           scale=np.array([[.12, .10, 12.]], "f4"), gray=np.array([.72], "f4"),
           alpha=np.array([.80], "f4"), id=np.array([0]), parent=np.array([-1]), born=np.array([1]))


def test():
    zero = st.radii(k, src)
    theta = .20
    turned = np.array([[np.cos(theta/2), 0., np.sin(theta/2), 0.]], "f4")
    raw = st.radii(k, src, turned)
    exact = np.sqrt(.3+25*(.12**2*np.cos(theta)**2+144*np.sin(theta)**2))
    need(abs(exact-raw[0, 0]) < 1.e-5, "analytic radius")
    proposals = []
    for sign in (1, -1):
        t = torch.tensor(sign*turned)
        bind = st.limit(t, torch.tensor(q), torch.tensor(src["xyz"]),
                        torch.tensor(src["scale"]), torch.tensor(zero), k)
        proposals.append(t.numpy())
        need(bind.item() and (st.radii(k, src, t.numpy()) <= 1.50001*zero).all(), "rotation")
    need(np.array_equal(*proposals), "sign")
    scaled = st.radii(k, dict(src, scale=src["scale"]*5))
    need((scaled > 1.5*zero).all(), "no scale guarantee")
    # 两个同像素层只换顺序，半径未变，读出可变。
    a, b = .8, .8
    need(abs(a*1+(1-a)*b*0-(b*0+(1-b)*a*1)) > .6, "order")
    cams = io.backend(k)
    obs = np.zeros((2, 80, 96), "f4")
    obs[:, 39:43, 48:54] = .8
    target, mask = api.observations(k, obs, np.ones_like(obs, bool))
    steps = {}
    for arm in ("base", "freeze", "limit"):
        io.reset()
        m = api.Model(k, src)
        ctl = st.Control(m, src, arm)
        m.step(cams, target, mask)
        ctl.apply()
        f = m.export()
        r = st.radii(k, f)
        b = st.radii(k, f, q)
        if arm == "limit":
            need((r-b <= .50001*zero).all() and ctl.hits.item(), "Adam bound")
        if arm == "freeze":
            need(np.array_equal(q, f["quat"]), "frozen")
        steps[arm] = dict(r=r.tolist(), turn=st.angles(f["quat"], q).tolist())
    return dict(initial=zero.tolist(), proposed=raw.tolist(), limited=st.radii(k, src, proposals[0]).tolist(),
                scales_only=scaled.tolist(), first=steps)


if __name__ == "__main__":
    import json
    print(json.dumps(test(), indent=1))
