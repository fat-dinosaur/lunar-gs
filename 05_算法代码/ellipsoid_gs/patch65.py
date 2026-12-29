"""E065. Adapted from the Neon candidate, with stop-gradient weights and factorial controls."""
import torch
from ray import footprint, moments
from train_core import rotation


def patch_term(mean, var_mix, good, ox, oy, eye, k, images, support):
    """Weighted recentered correlation. Gate is a lagged multiplier, not part of its derivative."""
    dev = mean.device
    dtype = mean.dtype
    row, col = torch.meshgrid(
        torch.arange(oy, k.height, 8, device=dev),
        torch.arange(ox, k.width, 8, device=dev),
        indexing='ij',
    )
    row, col = row.flatten(), col.flatten()
    offs = torch.arange(-2, 3, device=dev)
    dy, dx = torch.meshgrid(offs, offs, indexing='ij')
    dy, dx = dy.flatten(), dx.flatten()
    kw = torch.exp(-(dx.to(dtype).square() + dy.to(dtype).square()) / (2.0 * (1.2 ** 2)))
    kw = (kw / kw.sum()).unsqueeze(0)
    r_p = row.unsqueeze(1) + dy.unsqueeze(0)
    c_e = col.unsqueeze(1) + dx.unsqueeze(0)
    in_e = (r_p >= 0) & (r_p < k.height) & (c_e >= 0) & (c_e < k.width)
    r_c = r_p.clamp(0, k.height - 1)
    c_ec = c_e.clamp(0, k.width - 1)
    sup_e = support[eye, r_c, c_ec] > 0
    sgn = float(2 * eye - 1)
    dest_p = c_e.to(dtype) + mean.unsqueeze(1) * sgn
    in_o = (dest_p >= 0.0) & (dest_p < float(k.width - 1))
    j0 = dest_p.floor().long()
    j0_c = j0.clamp(0, k.width - 2)
    j1_c = j0_c + 1
    t = (dest_p - j0.to(dtype)).clamp(0.0, 1.0)
    sup_o = (support[1 - eye, r_c, j0_c] > 0) & (support[1 - eye, r_c, j1_c] > 0)
    ok = good & (mean > 0.0) & (in_e & sup_e & in_o & sup_o).all(dim=1)
    if ok.any():
        pe = images[eye, r_c, c_ec].to(dtype)
        other = images[1 - eye].to(dtype)
        po = (1.0 - t) * other[r_c, j0_c] + t * other[r_c, j1_c]
        pe_c = pe - (pe * kw).sum(dim=1, keepdim=True)
        po_c = po - (po * kw).sum(dim=1, keepdim=True)
        var_e = (pe_c.square() * kw).sum(dim=1)
        var_o = (po_c.square() * kw).sum(dim=1)
        cov = (pe_c * po_c * kw).sum(dim=1)
        rho = cov / torch.sqrt((var_e + 1e-6) * (var_o + 1e-6))
        med_ve = var_e.detach()[ok].median()
        tau2 = (0.25 * med_ve).clamp_min(1e-6)
        g_tex = var_e.detach() / (var_e.detach() + tau2)
        g_basin = ((rho.detach() - 0.35) / 0.45).clamp(0.0, 1.0)
        g_thin = 1.0 / (1.0 + var_mix.detach() / (0.5 ** 2))
        gate = ok.to(dtype) * g_tex * g_basin * g_thin
        patch_loss = ((1.0 - rho) * gate).mean()
    else:
        patch_loss = mean.new_zeros(())
        gate = torch.zeros_like(mean)

    return patch_loss, gate


def terms(model, eye, images, valid, step, mode, support, full=False):
    if mode not in ('D', 'DT', 'DP', 'PDSA'):
        raise ValueError(mode)
    k = model.k
    x = model.xyz()
    z = x[:, 2]
    d = model.p[:, 2]
    u = model.p[:, 0] - eye * d
    v = model.p[:, 1]
    S, _, _, cond, _ = moments(x, rotation(model.q), model.s.exp(), eye, k)
    idx, _, _, g, w, good, ox, oy, nx, ny = footprint(
        u, v, z, model.a.sigmoid()[:, 0], S, k, valid[eye], step
    )

    def blend(values):
        return z.new_zeros(nx * ny).scatter_add_(0, g, w * values)

    mean = blend(d[idx])
    mix = blend((d[idx] - mean[g]).square())
    body = blend(cond[idx].clamp_min(0) * (d[idx] / z[idx].clamp_min(1e-3)).square())
    var = mix + 0.5 * body if mode in ('DT', 'PDSA') else mix
    compact = (torch.log1p(var / (0.12 ** 2)) * good).mean()
    patch, gate = z.new_zeros(()), torch.zeros_like(mean)
    if full or mode in ('DP', 'PDSA'):
        patch, gate = patch_term(mean, mix, good, ox, oy, eye, k, images, support)
    extra = .003 * patch if mode in ('DP', 'PDSA') else patch.new_zeros(())
    return .0002 * compact, extra, gate.detach().reshape(ny, nx), ox, oy


@torch.no_grad()
def inspect_gate(model, images, valid, support):
    """Use all 64 sampling offsets once on the same left-eye state."""
    out = torch.full_like(images[0], float('nan'))
    for step in range(1, 65):
        _, _, gate, ox, oy = terms(model, 0, images, valid, step, 'PDSA', support, True)
        out[oy::8, ox::8] = gate
    if not (torch.isfinite(out).all() and out.min() >= 0 and out.max() <= 1):
        raise ValueError('invalid gate')
    return out.cpu().numpy()
