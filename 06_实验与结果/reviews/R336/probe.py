"""可选原版核验器。仅对已审查、指纹完全相符的本地文件执行。"""
import hashlib
import inspect
import runpy
import sys
from pathlib import Path
import torch

DIGEST = 'e44134a8eea1d8bf8e7f66781ddd24b3a4c8893d36cb5bdf9ef5ad0b617dc343'
F64 = torch.float64


def source(path):
    if not __debug__ or hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError('requires reviewed file and active asserts')
    return runpy.run_path(str(path))


def record(src):
    calls = []
    shapes = {}
    counts = {}
    kernel = src['ellipsoid_ray_reference']
    checker = torch.autograd.gradcheck
    def watch(frame, event, value):
        if event != 'return':
            return
        code = frame.f_code
        if code is checker.__code__:
            calls.append(bool(value))
        elif code is kernel.__code__ and value is not None and len(counts) < 2:
            counts[len(counts)] = {k: int(v.sum()) for k, v in value.items()
                                   if v.dtype == torch.bool}
        elif code.co_name in ('f_vol', 'f_surf') and code.co_filename == inspect.getfile(kernel):
            shapes.setdefault(code.co_name, []).append([list(v.shape) for v in value])
    sys.setprofile(watch)
    try:
        src['run_cpu_self_tests']()
    finally:
        sys.setprofile(None)
    print('unit masks', counts)
    print('gradcheck returns', calls, {k: (len(v), v[0]) for k, v in shapes.items()})
    assert calls == [True, True] and len(shapes) == 2


def tensor(values):
    return torch.tensor(values, dtype=F64)


def edges(kernel):
    # 同一条射线，球心依次为命中、偏离、后方、内部、恰切、近截恰切、入口等号、出口等号。
    c = tensor([[0,0,4],[3,0,4],[0,0,-3],[0,0,1],[2,0,4],[2,0,0],[0,0,2],[0,0,-2]])
    d = tensor([[0,0,1]]).requires_grad_()
    p = [torch.zeros_like(d), d, c, torch.eye(3, dtype=F64).repeat(len(c),1,1),
         torch.ones_like(c), tensor([.6]*len(c))]
    out = kernel(*p)
    for k, a in out.items():
        if a.dtype == torch.bool:
            print(k, a.int().tolist()[0])
    print('category multiplicities', sum(out[k].int() for k in
          ('valid_front', 'is_miss', 'is_inside', 'is_behind')).tolist())
    print('miss tau', float(out['tau_semi'][0, 1].detach()))
    # 只取第一个有效点，此射线其余所有元素都不应影响它的导数。
    for field in ('t_enter', 'n_enter', 'x_enter', 'tau_semi', 'T_ray_total'):
        g = torch.autograd.grad(out[field].flatten()[0], d, retain_graph=True)[0]
        print('gradient', field, g.tolist())
    only = kernel(*(p[:2]+[v[:1] for v in p[2:]]))
    print('single dx/dd', torch.autograd.grad(only['x_enter'][0,0,0], d)[0].tolist())
    for label, idx, v in [('zero_d', 1, torch.zeros_like(d)), ('zero_axis', 4, p[4]*0),
                          ('negative_axis', 4, -p[4]), ('alpha1', 5, p[5]*0+1)]:
        trial = p.copy()
        trial[idx] = v
        tau = kernel(*trial)['tau_semi']
        print(label, 'finite optical depths', int(tau.isfinite().sum()), '/', tau.numel())


def physical(kernel):
    from independent.quadrature import integral
    import math
    def call(o, d, c, R, s, k, near):
        p = [tensor(x).unsqueeze(0) for x in (o, d, c, R, s)]
        return kernel(*p, tensor([.6]), kappa=k, t_near=near)
    r = (tensor([[-10,2,11],[10,-5,10],[5,14,2]])/15).tolist()
    inputs = ([-2.1,.6,.9], [7,-1,3], [.25,.45,1.85], r, [.35,.90,1.8])
    out = call(*inputs, 1.2, 2.1)
    ref = 1/math.sqrt(sum(s**-2 for s in inputs[-1])/3)
    recovered = out['tau_semi'].item()*math.sqrt(2*math.pi)*ref/(-math.log(.4))
    print('line length', recovered, 'quadrature', integral(*inputs, 2.1),
          'truncated', integral(*inputs, 2.1, 1.2))
    assert abs(recovered - integral(*inputs, 2.1)) < 1.e-9
    assert out['is_inside'].item()
    cs = math.sqrt(.5)
    rot = [[cs,-cs,0],[cs,cs,0],[0,0,1]]
    out = call([-3,1,0], [4,0,0], [0,0,0], rot, [2,1,3], 1., 0.)
    exact = 3+(3-2*math.sqrt(6))/5
    print('rotated front', out['t_enter'].item(), 'analytic', exact)
    assert abs(out['t_enter'].item()-exact) < 1.e-9
    ident = torch.eye(3, dtype=F64)
    d = tensor([[1/3,0,1]]).requires_grad_()
    result = kernel(torch.zeros_like(d), d, tensor([[0,0,3]]), ident[None],
                    torch.ones_like(d), tensor([.6]), kappa=1.)
    z = result['x_enter'][0,0,2]
    slope = torch.autograd.grad(z,d)[0][0,0]
    print('axial z & derivative', z.item(), slope.item())
    assert abs(z.item()-2.4) < 1.e-9 and abs(slope.item()-5.76) < 1.e-5
    for v in ([1,1,1], [1,2,4]):
        out = call([-40*i for i in v], v, [0,0,0], ident.tolist(), [1,2,4], 2., 0.)
        print('reference direction', v, 'opacity', 1-out['T_semi'].item())


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print('torch', torch.__version__, 'device', torch.tensor([1.]).device)
    original = source(Path(sys.argv[1]))
    record(original)
    edges(original['ellipsoid_ray_reference'])
    physical(original['ellipsoid_ray_reference'])
