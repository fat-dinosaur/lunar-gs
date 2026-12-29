"""E069. Directly constrain the rendered depth, never a stored evaluation mask."""
import torch
from patch65 import patch_term


@torch.no_grad()
def build_weights(raw, valid, images, support):
    good=(raw>0) & torch.isfinite(raw) & (valid[0]>0)
    obs=torch.where(good,raw,torch.zeros_like(raw)).float()
    gate=torch.full_like(obs,float('nan'))
    h,w=obs.shape
    # Only shape is needed. Width and height are from the input images.
    from types import SimpleNamespace
    dims=SimpleNamespace(width=w,height=h)
    for oy in range(8):
        for ox in range(8):
            d=obs[oy::8,ox::8].flatten()
            use=good[oy::8,ox::8].flatten()
            _,weight=patch_term(d,torch.zeros_like(d),use,ox,oy,0,dims,images,support)
            gate[oy::8,ox::8]=weight.reshape_as(gate[oy::8,ox::8])
    if not (good.any() and gate.isfinite().all() and (gate>=0).all() and (gate<=1).all()):
        raise ValueError('observation coverage')
    values=gate[good]
    uniform,permuted=torch.zeros_like(gate),torch.zeros_like(gate)
    uniform[good]=values.mean()
    order=torch.randperm(values.numel(),generator=torch.Generator().manual_seed(69))
    permuted[good]=values[order.to(gate.device)]
    return obs,good,gate,uniform,permuted


def penalty(raw,weight,alpha,az,fb,metric_depth):
    # alpha and az come from one differentiable rendering. Only the support switch is frozen.
    valid=(raw>0) & (alpha.detach()>=.5) & (az.detach()>1.e-6)
    safe_az=torch.where(valid,az,torch.ones_like(az))
    safe_alpha=torch.where(valid,alpha,torch.ones_like(alpha))
    if metric_depth:
        error=(safe_az/safe_alpha-fb/raw.clamp_min(1.))/.01
    else:
        error=(fb*safe_alpha/safe_az-raw)/.25
    value=.001*(torch.log1p(error.square())*weight*valid).mean()
    return value,valid


def train_term(model,cam,weights,mode):
    raw,good,gate,uniform,permuted=weights
    weight={'U':uniform,'S':permuted}.get(mode,gate)
    packed,_=model.render(cam,measure=True)
    _,alpha,az=packed.unbind(0)
    return penalty(raw,weight,alpha,az,model.k.fx*model.k.base,mode=='H')
