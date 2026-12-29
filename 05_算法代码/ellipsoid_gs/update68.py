"""Actual updates for E068. Inspect changes before unit-quaternion and box projection."""
import torch
from neo68 import hook, _compute_binocular_lock

ARMS=('D','N','H','L','U','Z','X','K','J')
OPTS={'H':dict(use_inverse_adam=False),'L':dict(use_zncc_lock=False),
      'U':dict(use_sym_stereo=False),'Z':dict(kappa_eps_p=0.,kappa_eps_qs=0.),'X':dict(direct=True)}
WATCH=(1,10,40,41,60,80,81,100,120)


def damp(model,step,mode,ctx,images,support):
    # Same age as the shadow rule, independent of parameter order.
    age=step-1-torch.as_tensor(model.meta['born'],device=model.p.device,dtype=model.p.dtype)
    ramp=min(1.,.25+.75*(step/10.))*(.3+.7*(age/5.)).clamp(.3,1.)
    cool=max(.2,min(1.,1.-.8*((step-40.)/50.)))
    w=_compute_binocular_lock(model,images,support,ctx) if mode=='K' else torch.zeros_like(age)
    ctx['last_lock_mean']=float(w.mean())
    gu,_,gd=model.p.grad.unbind(1)
    # Heuristic sign check on the TOTAL gradient, not per-view support.
    disagree=(gu+gd)*gd<=0.
    du=ramp*(1.-w*(1.-.1*cool))
    dd=ramp*(1.-w*(1.-.15*cool))*(1.-.5*w*disagree.float())
    qs=(ramp*(1.-.85*w*(1.-.25*cool)))[:,None]
    return [torch.stack((du,du,dd),dim=1),qs,qs]


@torch.no_grad()
def update(model,step,mode,ctx,images,support,records):
    if mode not in ARMS:
        raise ValueError(mode)
    opt=model.opt
    ctx.setdefault('cfg',OPTS.get(mode,{}).copy())
    factors=None
    targets={}
    if mode in ('K','J'):
        factors=damp(model,step,mode,ctx,images,support)
    elif mode!='D':
        targets=hook(model,step,ctx,images,support)
    watch=step in WATCH
    before=[p.detach().clone() for p in model.params] if watch or mode in ('X','J','K') else []
    opt.step()
    if factors is not None:
        for i,p in enumerate(model.params[:3]):
            p.copy_(before[i]+(p-before[i])*factors[i])
    if mode=='X':
        for i,(p,g) in enumerate(zip(model.params,opt.param_groups,strict=True)):
            if id(p) in targets:
                p.copy_(before[i]-g['lr']*targets[id(p)])
    if watch:
        row=dict(step=step,mean_gate=ctx.get('last_lock_mean'),blocks={})
        for i,(name,p,g) in enumerate(zip('pqsac',model.params,opt.param_groups,strict=True)):
            if g['params'][0] is not p or not torch.isfinite(p).all():
                raise ValueError('unexpected optimiser parameter')
            change=before[i]-p
            measured=change/g['lr']
            r=dict(mean_step=float(change.abs().mean()),rms=float(measured.square().mean().sqrt()))
            if name=='p':
                r['mean_abs_d_px']=float(change[:,2].abs().mean())
            if id(p) in targets:
                target=targets[id(p)]
                err=(measured-target).abs()
                r.update(target_rms=float(target.square().mean().sqrt()),error_rms=float(err.square().mean().sqrt()),
                         over_01=float((err>.1).float().mean()))
            row['blocks'][name]=r
        records.append(row)
