"""Pinned GraphDeco API. Custom calibrated, fixed-topology training loop. Not train.py."""
from pathlib import Path
import hashlib, importlib.util, json, os, sys
import torch
from torch.nn.functional import normalize
import numpy as np

def load_graphdeco():
    path=Path(os.environ['LUNAR_DGR']).resolve()/'diff_gaussian_rasterization'
    lock=Path(__file__).resolve().parents[1]/'official_probe'/'evidence.json'
    expected=json.loads(lock.read_text('utf8'))['environment']
    for filename, key in [('_C.pyd','extension_sha256'),('__init__.py','package_sha256')]:
        if hashlib.sha256((path/filename).read_bytes()).hexdigest()!=expected[key]:
            raise RuntimeError('E012 local build mismatch. See official_probe/README.md.')
    if torch.__version__!='2.5.1+cu124' or torch.cuda.get_device_capability(0)!=(8,9):
        raise RuntimeError('This binary replay targets the recorded local stack.')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(768*2**20/torch.cuda.get_device_properties(0).total_memory)
    spec=importlib.util.spec_from_file_location(path.name,path/'__init__.py')
    mod=importlib.util.module_from_spec(spec)
    sys.modules[path.name]=mod
    spec.loader.exec_module(mod)
    if Path(mod._C.__file__).resolve()!=(path/'_C.pyd'):
        raise RuntimeError('Unexpected extension')
    return mod

def cuda(x):
    return torch.as_tensor(x, device='cuda', dtype=torch.float32).contiguous()

def matrix(k, cx_world, near=.21, far=120.):
    w,h=k.width,k.height
    tx,ty=w/(2*k.fx),h/(2*k.fy)
    V=np.eye(4)
    V[0,3]=-cx_world
    P=np.array([[1/tx,0,2*(k.cx+.5)/w-1,0],
                [0,1/ty,2*(k.cy+.5)/h-1,0],
                [0,0,far/(far-near),-near*far/(far-near)],[0,0,1.,0.]])
    return V,P@V,tx,ty

def cameras(k,gs):
    def cam(eye):
        V,P,tx,ty=matrix(k,eye)
        settings=gs.GaussianRasterizationSettings(image_height=k.height,image_width=k.width,
            tanfovx=float(tx),tanfovy=float(ty),bg=cuda([0,0,0]),scale_modifier=1.,
            viewmatrix=cuda(V.T),projmatrix=cuda(P.T),sh_degree=0,
            campos=cuda([eye,0,0]),prefiltered=False,debug=False,antialiasing=False)
        return gs.GaussianRasterizer(raster_settings=settings)
    return cam(0.), cam(k.base)

def logit(x):
    return torch.logit(x.clamp(.002,.998))

class Cloud:
    def __init__(self, xyz, colors, pixel, opacity=.68, scale=(.70,.70,.32)):
        self.initial=xyz.reshape(-1,3).clone().detach()
        n=len(self.initial)
        self.x=self.initial.clone()
        self.a=logit(cuda([[opacity]]).repeat(n,1))
        self.c=logit(colors.reshape(-1,1).detach().clone())
        self.q=cuda([[1,0,0,0]]).repeat(n,1)
        self.s=torch.log(pixel.reshape(-1,1)*cuda(scale))
        for p in self.parameters():
            p.requires_grad_()

    def parameters(self):
        return self.x,self.c,self.a,self.s,self.q

    def adam(self, position_step, factor=1.):
        rates=[position_step,.045,.035,.008,.005]
        return torch.optim.Adam([{'params':[p], 'lr':factor*v} for p,v in zip(self.parameters(),rates)],
                                betas=(.9,.999),eps=1e-8,foreach=False,fused=True)

    def render(self, camera, auxiliary=False, screen=None):
        if screen is None:
            screen=torch.zeros_like(self.x)
        z=self.x[:,2:3]
        colors=torch.cat([torch.ones_like(z),z,1/z],1) if auxiliary else self.c.sigmoid().expand(-1,3).contiguous()
        result=camera(means3D=self.x,means2D=screen,opacities=self.a.sigmoid(),colors_precomp=colors,
            scales=self.s.exp(),rotations=normalize(self.q,dim=1))
        return result[0]

    def read(self, camera):
        a,az,ai=self.render(camera,True).unbind(0)
        return az/a.clamp_min(1.e-8),a,a/ai.clamp_min(1.e-8)

def calibrated_loss(cloud,cams,images,valid):
    pred=torch.stack([cloud.render(c)[0] for c in cams])
    d=(pred-images)*valid
    return d.square().sum()/valid.sum()
