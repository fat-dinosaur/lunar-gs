"""Our full-rank calibrated stereo optimiser. Supply a differentiable CUDA splatter."""
import numpy as np
import torch
from torch.nn.functional import normalize

from field import validate, split_np


def tensor(x):
    return torch.as_tensor(np.ascontiguousarray(x),device='cuda',dtype=torch.float32)


def array(t):
    return t.detach().cpu().numpy()


def rotation(q):
    w,x,y,z=normalize(q,dim=1).unbind(1)
    return torch.stack((1-2*y*y-2*z*z,2*(x*y-w*z),2*(x*z+w*y),
                        2*(x*y+w*z),1-2*x*x-2*z*z,2*(y*z-w*x),
                        2*(x*z-w*y),2*(y*z+w*x),1-2*x*x-2*y*y),1).reshape(-1,3,3)


class Model:
    def __init__(self,k,state):
        self.k=k
        self.n=validate(state)
        x=state['xyz']
        self.p=tensor(np.column_stack((k.project(x),k.fx*k.base/x[:,2])))
        self.q=tensor(state['quat'])
        self.s=tensor(state['scale']).log()
        self.a=torch.logit(tensor(state['alpha']).clamp(1.e-5,1.-1.e-5))[:,None].contiguous()
        self.c=torch.logit(tensor(state['gray']).clamp(1.e-5,1.-1.e-5))[:,None].contiguous()
        self.meta={j:state[j].copy() for j in ('id','parent','born')}
        self.params=(self.p,self.q,self.s,self.a,self.c)
        for v in self.params:
            v.requires_grad_()
        rates=(.035,.006,.018,.04,.035)
        self.opt=torch.optim.Adam([dict(params=[p],lr=r) for p,r in zip(self.params,rates,strict=True)],
                                  eps=1.e-10,betas=(.9,.999),foreach=False,fused=True)
        self.heat=torch.zeros((self.n,2,4),device='cuda')
        self.seen=torch.zeros((self.n,2),device='cuda')

    def xyz(self):
        k=self.k
        u,v,d=self.p.unbind(1)
        z=k.fx*k.base/d
        return torch.stack(((u-k.cx)*z/k.fx,(v-k.cy)*z/k.fy,z),1)

    @torch.no_grad()
    def export(self):
        out=dict(xyz=array(self.xyz()),quat=array(normalize(self.q,dim=1)),scale=array(self.s.exp()),
                 alpha=array(self.a.sigmoid().flatten()),gray=array(self.c.sigmoid().flatten()),**self.meta)
        validate(out)
        return out

    def render(self,camera,screen=None,measure=False):
        x=self.xyz()
        if screen is None:
            screen=torch.zeros_like(x)
        col=self.c.sigmoid()
        colors=(torch.cat((col,torch.ones_like(col),x[:,2:]),1) if measure
                else col.expand(-1,3).contiguous())
        ans=camera(means3D=x,means2D=screen,opacities=self.a.sigmoid(),colors_precomp=colors,
                   scales=self.s.exp(),rotations=normalize(self.q,dim=1))
        return ans[0],ans[1]

    @torch.no_grad()
    def read(self,camera):
        packed,_=self.render(camera,measure=True)
        gray,a,az=packed.unbind(0)
        z=torch.where(a>1.e-6,az/a.clamp_min(1.e-6),torch.zeros_like(a))
        return dict(image=array(gray),alpha=array(a),z=array(z))

    @torch.no_grad()
    def sensitivity(self,eye,grad,radii):
        # The reference backend returns a projected centre gradient. Correct
        # for its NDC-to-pixel factors before comparing physical displacements.
        k=self.k
        x=self.xyz()
        z=x[:,2,None]
        axes=rotation(self.q)*self.s.exp()[:,None,:]
        dx=(axes[:,0,:]-((x[:,0,None]-eye*k.base)/z)*axes[:,2,:])*(k.fx/z)
        dy=(axes[:,1,:]-(x[:,1,None]/z)*axes[:,2,:])*(k.fy/z)
        gx,gy=grad[:,0,None]*(2/k.width),grad[:,1,None]*(2/k.height)
        h=(gx*dx+gy*dy).abs()
        self.heat[:,eye,:3]+=h
        self.heat[:,eye,3]+=torch.sqrt(gx[:,0]**2+gy[:,0]**2)
        self.seen[:,eye]+=(radii>0).float()

    def train_step(self,cameras,photos,ok):
        self.opt.zero_grad(set_to_none=True)
        screens=[]
        ras=[]
        loss=0.
        for i,cam in enumerate(cameras):
            screen=torch.zeros_like(self.p,requires_grad=True)
            out,r=self.render(cam,screen)
            loss=loss+.5*((out[0]-photos[i]).square()*ok[i]).sum()/ok[i].sum()
            ras.append(r)
            screens.append(screen)
        loss.backward()
        for i in range(2):
            self.sensitivity(i,screens[i].grad,ras[i])
        self.opt.step()
        with torch.no_grad():
            self.p[:,2].clamp_(48.,396.)
            self.q.copy_(normalize(self.q,dim=1))
            self.s.clamp_(-11.,-1.5)
            self.a.clamp_(-9.,9.)
            self.c.clamp_(-9.,9.)
        return loss.detach()

    @torch.no_grad()
    def evolve(self,method,step):
        state=self.export()
        n=self.n
        if method=='fixed':
            self.heat.zero_()
            self.seen.zero_()
            return self,dict(step=step,count=n,removed=0,split=0)
        k=int(.12*n)
        j=int(.02*n)
        heat=array(self.heat)
        v=array(self.seen)
        if not np.isfinite(heat).all():
            raise ValueError('invalid screen gradients')
        if method=='photo':
            ranks=heat[:,:,3].sum(1)
            axes=state['scale'].argmax(1)
        elif method in ('axis','adaptive'):
            scores=(heat[:,:,:3].sum(1) if method=='axis'
                    else np.minimum(heat[:,0,:3],heat[:,1,:3]))
            ranks=scores.max(1)
            axes=scores.argmax(1)
        else:
            raise ValueError(method)
        # Deterministic tie handling; reserve disjoint parent and death sets.
        quality=state['alpha']*(1.+v.sum(1))
        dead=np.argsort(quality,kind='stable')[:j]
        ranks[dead]=-1.
        take=np.argsort(-ranks,kind='stable')[:k]
        keep=np.ones(n,dtype=bool)
        keep[dead]=False
        keep[take]=False
        keep=np.flatnonzero(keep)
        chosen=axes[take]
        children,scale=split_np(*(state[x][take] for x in ('xyz','scale','quat')),chosen)
        full=np.concatenate((keep,take.repeat(2)))
        y={name:arr[full].copy() for name,arr in state.items()}
        start=len(keep)
        idx=np.arange(int(state['id'].max())+1,int(state['id'].max())+1+2*k,dtype=np.int64)
        y['id'][start:]=idx
        y['parent'][start:]=state['id'][take].repeat(2)
        y['born'][start:]=step
        y['xyz'][start:]=children.reshape(-1,3)
        y['scale'][start:]=scale.repeat(2,0)
        y['alpha'][start:]=1.-np.sqrt(1.-y['alpha'][start:])
        new=Model(self.k,y)
        # Survivors retain their moments; children start with zero moments.
        # Adam's time step belongs to each parameter tensor, as in PyTorch.
        select=torch.as_tensor(keep,dtype=torch.long,device='cuda')
        for old,fresh in zip(self.params,new.params,strict=True):
            fresh[:start].copy_(old[select])
            hist=self.opt.state[old]
            dst=new.opt.state[fresh]
            dst['step']=hist['step'].clone()
            for name in ('exp_avg','exp_avg_sq'):
                dst[name]=torch.zeros_like(fresh)
                dst[name][:start].copy_(hist[name][select])
        event=dict(step=step,count=new.n,removed=j,split=k,positive=int((ranks[take]>0).sum()),
                   axes=np.bincount(chosen,minlength=3).tolist(),both=int((v[take].min(1)>0).sum()))
        return new,event
