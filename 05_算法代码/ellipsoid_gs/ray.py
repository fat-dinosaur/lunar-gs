"""Differentiable local disparity on a *fixed current* set of front-to-back weights."""
import torch
from train_core import rotation


def moments(x,rot,scales,eye,k):
    """Per-Gaussian screen covariance, depth regression and the residual variance.

    Let L = R diag(s). The rows of JL are a and b. Their cross product is
    orthogonal to both, so its direction spans the remaining innovation.
    Screen blur is not part of this regression.
    """
    dx=x[:,0]-eye*k.base
    z=x[:,2]
    y=x[:,1]
    L=rot*scales[:,None,:]
    depth=L[:,2,:]
    ray=torch.stack((dx/z,y/z,torch.ones_like(z)),1)
    a=(L[:,0,:]-ray[:,0,None]*depth)*(k.fx/z[:,None])
    b=(L[:,1,:]-ray[:,1,None]*depth)*(k.fy/z[:,None])
    aa,ab,bb=(a*a).sum(1),(a*b).sum(1),(b*b).sum(1)
    c=torch.cross(a,b,dim=1)
    det=c.square().sum(1).clamp_min(1.e-20)
    # Reciprocal basis for regression, more stable than a large Schur subtraction.
    bx=(depth*torch.cross(b,c,dim=1)).sum(1)/det
    by=(depth*torch.cross(c,a,dim=1)).sum(1)/det
    cond=(depth*c).sum(1).square()/det
    marginal=(L*ray[:,:,None]).sum(1).square().sum(1)/ray.square().sum(1)
    return (aa,ab,bb),bx,by,cond,marginal


@torch.no_grad()
def footprint(u,v,z,opacity,S,k,valid,step):
    """Rasterize at one pixel in each 8x8 cell. Nearest 4x4 such rays per splat.

    Local training surrogate. No derivatives of footprint, discrete support,
    alpha order, early termination, or the weights themselves.
    """
    phase=(step-1)%64
    ox,oy=phase%8,phase//8
    w,h=len(range(ox,k.width,8)),len(range(oy,k.height,8))
    offsets=torch.arange(-1,3,device=u.device)
    dx=offsets.repeat(4)
    dy=offsets.repeat_interleave(4)
    iu=torch.floor((u-ox)/8).long()[:,None]+dx[None,:]
    iv=torch.floor((v-oy)/8).long()[:,None]+dy[None,:]
    gx=iu*8+ox
    gy=iv*8+oy
    x=gx-u[:,None]
    y=gy-v[:,None]
    aa,ab,bb=S
    aa,bb=aa+.3,bb+.3
    det=(aa*bb-ab*ab).clamp_min(1.e-12)
    norm=(bb[:,None]*x*x+aa[:,None]*y*y-2*ab[:,None]*x*y)/det[:,None]
    alpha=(opacity[:,None]*torch.exp(-.5*norm)).clamp_max(.99)
    mask=(alpha>=1/255.) & (iu>=0) & (iv>=0) & (iu<w) & (iv<h)
    idx,j=torch.where(mask)
    pix=iv[idx,j]*w+iu[idx,j]
    weights=alpha[idx,j]
    # Sort by integer ray first and exact unquantized centre depth second.
    iz=torch.argsort(z[idx],stable=True)
    order=iz[torch.argsort(pix[iz],stable=True)]
    pix,idx,weights=pix[order],idx[order],weights[order]
    _,counts=torch.unique_consecutive(pix,return_counts=True)
    first=counts.cumsum(0)-counts
    ptr=torch.repeat_interleave(first,counts,output_size=pix.numel())
    prefix=torch.cat((weights.new_zeros(1,dtype=torch.double),
                      torch.log1p(-weights.double()).cumsum(0)))
    logt=prefix[:-1]-prefix[ptr]
    live=(prefix[1:]-prefix[ptr])>=-9.210340371976184
    raw=weights*torch.exp(logt).float()*live
    py,px=(pix//w)*8+oy,(pix%w)*8+ox
    a=weights.new_zeros(w*h).scatter_add_(0,pix,raw)
    weight=raw/a[pix].clamp_min(1.e-6)
    return (idx,px,py,pix,weight,
            ((a>=.5)&(valid[oy::8,ox::8].reshape(-1)>0)),ox,oy,w,h)


def auxiliary(model,eye,images,valid,step,mode,support):
    k=model.k
    x=model.xyz()
    z=x[:,2]
    d=model.p[:,2]
    u=model.p[:,0]-eye*d
    v=model.p[:,1]
    S,bx,by,cond,margin=moments(x,rotation(model.q),model.s.exp(),eye,k)
    idx,px,py,g,w,good,ox,oy,nx,ny=footprint(u,v,z,model.a.sigmoid()[:,0],S,k,valid[eye],step)
    def blend(values):
        return z.new_zeros(nx*ny).scatter_add_(0,g,w*values)
    if mode=='M':
        val=z[idx]
    elif mode in ('D','P'):
        val=d[idx]
    else:
        dz=bx[idx]*(px-u[idx])+by[idx]*(py-v[idx])
        val=d[idx]-(d[idx]/z[idx])*dz
    mean=blend(val)
    variance=blend((val-mean[g]).square())
    if mode=='M':
        variance=variance+blend(margin[idx])
    if mode=='T':
        variance=variance+blend(cond[idx]*(d[idx]/z[idx]).square())
    scale2=.01**2 if mode=='M' else .12**2
    compact=(torch.log1p(variance/scale2)*good).mean()
    reproj=z.new_zeros(())
    if mode in ('P','CP'):
        row,col=torch.meshgrid(torch.arange(oy,k.height,8,device=z.device),
                               torch.arange(ox,k.width,8,device=z.device),indexing='ij')
        row,col=row.flatten(),col.flatten()
        dest=col+mean*(2*eye-1)
        j=dest.floor().long().clamp(0,k.width-2)
        t=(dest-j).clamp(0.,1.)
        # Opposite validity uses geometric support. The training crop does not
        # constrain the other eye's loss mask to be true for a visible sample.
        ok=good & (dest>=0) & (dest<k.width-1) & (mean>0)
        ok &= support[1-eye,row,j] & support[1-eye,row,j+1]
        other=images[1-eye]
        residual=(1-t)*other[row,j]+t*other[row,j+1]-images[eye,row,col]
        reproj=((torch.sqrt(residual.square()+.01**2)-.01)*ok).mean()
    if mode=='M':
        return .02*compact
    return .5*(.0004*compact*(mode!='P')+.05*reproj)
