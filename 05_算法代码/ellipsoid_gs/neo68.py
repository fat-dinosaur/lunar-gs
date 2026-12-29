"""E068. Research implementation based on a Gemini Neon XHigh proposal.

Moment buffers, per-coordinate clipping and heuristic lock equations follow
the proposed inverse-step arm. No claims of exact inversion or uncertainty
calibration. Compare with simpler controls in update68.py.
"""
import math
import numpy as np
import torch
import torch.nn.functional as F

def _find_adam_hyper(opt: torch.optim.Optimizer, param: torch.Tensor):
    for grp in opt.param_groups:
        if any(p is param for p in grp["params"]):
            b1, b2 = grp["betas"]
            return float(b1), float(b2), float(grp["eps"])
    raise ValueError('unregistered parameter')

def _remap_lineage(prev_ids: np.ndarray, cur_ids: np.ndarray, cur_parents: np.ndarray):
    order = np.argsort(prev_ids)
    sp = prev_ids[order]

    def _lookup(keys: np.ndarray):
        pos = np.searchsorted(sp, keys)
        pos_c = np.clip(pos, 0, len(sp) - 1)
        hit = (pos < len(sp)) & (sp[pos_c] == keys)
        return np.where(hit, order[pos_c], -1), hit

    surv_idx, is_surv = _lookup(cur_ids)
    par_idx, has_par = _lookup(cur_parents)
    return surv_idx, is_surv, par_idx, has_par

def _sync_shadow_topology(model, step: int, ctx: dict, dev: torch.device):
    cur_ids = np.asarray(model.meta["id"])
    cur_parents = np.asarray(model.meta["parent"])
    prev_ids = ctx.get("ids", None)

    if prev_ids is not None and len(prev_ids) == len(cur_ids) and np.array_equal(prev_ids, cur_ids):
        return

    n = len(cur_ids)
    if prev_ids is None or len(prev_ids) == 0:
        ctx["shadow"] = {}
        ctx["split_age"] = torch.full((n,), 0, device=dev, dtype=torch.int32)
    else:
        surv_idx, is_surv, par_idx, has_par = _remap_lineage(prev_ids, cur_ids, cur_parents)
        surv_t = torch.as_tensor(np.maximum(surv_idx, 0), device=dev, dtype=torch.long)
        is_surv_t = torch.as_tensor(is_surv, device=dev, dtype=torch.bool)
        par_t = torch.as_tensor(np.maximum(par_idx, 0), device=dev, dtype=torch.long)
        has_par_t = torch.as_tensor(has_par, device=dev, dtype=torch.bool)

        new_shadow = {}
        for key, (m_old, v_old, t_old) in ctx.get("shadow", {}).items():
            d_dim = m_old.shape[1]
            m_new = torch.zeros((n, d_dim), device=dev, dtype=torch.float32)
            v_new = torch.zeros((n, d_dim), device=dev, dtype=torch.float32)
            t_new = torch.zeros((n, 1), device=dev, dtype=torch.float32)
            m_new[is_surv_t] = m_old[surv_t[is_surv_t]]
            v_new[is_surv_t] = v_old[surv_t[is_surv_t]]
            t_new[is_surv_t] = t_old[surv_t[is_surv_t]]

            child_mask = (~is_surv_t) & has_par_t
            if child_mask.any():
                v_new[child_mask] = v_old[par_t[child_mask]]
                t_new[child_mask] = t_old[par_t[child_mask]].clamp_min(1.0)
            new_shadow[key] = (m_new, v_new, t_new)

        age_old = ctx["split_age"]
        age_new = torch.zeros((n,), device=dev, dtype=torch.int32)
        age_new[is_surv_t] = age_old[surv_t[is_surv_t]]
        ctx["shadow"] = new_shadow
        ctx["split_age"] = age_new

    ctx["ids"] = cur_ids.copy()
    ctx["last_topo_step"] = step

def _compute_binocular_lock(model, images: torch.Tensor, support: torch.Tensor, ctx: dict):
    """Zero-GT 5x5 binocular ZNCC + texture + photometric settledness -> w_lock in [0, 1]."""
    dev = model.p.device
    img = torch.as_tensor(images, device=dev, dtype=torch.float32)
    sup = torch.as_tensor(support, device=dev, dtype=torch.bool)
    _, H, W = img.shape

    if "offsets5" not in ctx or ctx["offsets5"].device != dev:
        ax = torch.arange(-2, 3, device=dev, dtype=torch.float32)
        oy, ox = torch.meshgrid(ax, ax, indexing="ij")
        ctx["offsets5"] = torch.stack((ox.reshape(-1), oy.reshape(-1)), dim=1)
    off = ctx["offsets5"]

    u, v, d = model.p.unbind(1)
    pack_L = torch.stack((img[0], sup[0].float()), dim=0).unsqueeze(0)
    pack_R = torch.stack((img[1], sup[1].float()), dim=0).unsqueeze(0)

    sx = 2.0 / max(W - 1, 1)
    sy = 2.0 / max(H - 1, 1)

    uL = (u[:, None] + off[None, :, 0]) * sx - 1.0
    vL = (v[:, None] + off[None, :, 1]) * sy - 1.0
    uR = (u[:, None] - d[:, None] + off[None, :, 0]) * sx - 1.0

    grid_L = torch.stack((uL, vL), dim=-1).unsqueeze(0)
    grid_R = torch.stack((uR, vL), dim=-1).unsqueeze(0)

    sL = F.grid_sample(pack_L, grid_L, mode="bilinear", padding_mode="zeros", align_corners=True)[0]
    sR = F.grid_sample(pack_R, grid_R, mode="bilinear", padding_mode="zeros", align_corners=True)[0]
    pL, okL = sL[0], sL[1] > 0.99
    pR, okR = sR[0], sR[1] > 0.99

    ok = okL & okR
    cnt = ok.sum(dim=1).float()
    denom = cnt.clamp_min(1.0)
    muL = (pL * ok).sum(dim=1, keepdim=True) / denom[:, None]
    muR = (pR * ok).sum(dim=1, keepdim=True) / denom[:, None]

    rL = (pL - muL) * ok
    rR = (pR - muR) * ok
    varL = (rL * rL).sum(dim=1)
    varR = (rR * rR).sum(dim=1)
    stdL = torch.sqrt(varL / denom)
    stdR = torch.sqrt(varR / denom)
    zncc = (rL * rR).sum(dim=1) / torch.sqrt(varL * varR + 1e-12)

    tex_ok = (cnt >= 15.0) & (stdL > 0.008) & (stdR > 0.008)
    c_zncc = ((zncc - 0.65) / 0.25).clamp(0.0, 1.0) * tex_ok.float()

    gray_pred = torch.sigmoid(model.c[:, 0])
    gray_obs = 0.5 * (muL[:, 0] + muR[:, 0])
    c_col = ((0.06 - (gray_pred - gray_obs).abs()) / 0.04).clamp(0.0, 1.0)

    w_lock = c_zncc * (0.35 + 0.65 * c_col)
    return w_lock

def _shadow_target_step(
    key: str, g_in: torch.Tensor, ctx: dict, b1: float, b2: float, kappa_eps: float
):
    """Shadow EMA with per-column adaptive floor. This is an optimisation heuristic."""
    sh = ctx["shadow"]
    if key not in sh:
        sh[key] = (
            torch.zeros_like(g_in),
            torch.zeros_like(g_in),
            torch.zeros((g_in.shape[0], 1), device=g_in.device, dtype=torch.float32),
        )
    m, v, t = sh[key]
    m.mul_(b1).add_(g_in, alpha=1.0 - b1)
    v.mul_(b2).addcmul_(g_in, g_in, value=1.0 - b2)
    t.add_(1.0)

    m_hat = m / (1.0 - b1 ** t)
    v_hat = v / (1.0 - b2 ** t)
    rms = torch.sqrt(v_hat)
    eps_cols = []
    for j in range(g_in.shape[1]):
        col = rms[:, j]
        act = col > 1e-12
        med = col[act].median() if act.any() else col.new_tensor(1e-10)
        eps_cols.append(kappa_eps * med)
    eps_phys = torch.stack(eps_cols, dim=0).unsqueeze(0)
    return m_hat / (rms + eps_phys + 1e-12)

def _rewrite_grad_for_adam(
    param: torch.Tensor,
    u_star: torch.Tensor,
    opt: torch.optim.Optimizer,
    g_fallback: torch.Tensor,
    use_inverse_adam: bool = True,
):
    """Candidate inverse step. Clipping and fallback mean exact agreement is not guaranteed."""
    if not use_inverse_adam:
        param.grad.copy_(g_fallback)
        return

    b1, b2, eps = _find_adam_hyper(opt, param)
    st = opt.state.get(param, None)
    if st is None or "exp_avg" not in st or "exp_avg_sq" not in st:
        param.grad.copy_(g_fallback)
        return

    step_val = st["step"]
    t_next = (int(step_val.item()) if torch.is_tensor(step_val) else int(step_val)) + 1
    m_prev = st["exp_avg"].double()
    v_prev = st["exp_avg_sq"].double()

    bc1 = 1.0 - b1 ** t_next
    bc2 = 1.0 - b2 ** t_next
    c1 = (1.0 - b1) / bc1
    c2 = (1.0 - b2) / bc2
    a1 = (b1 / bc1) * m_prev
    a2 = (b2 / bc2) * v_prev

    u_cap = 0.92 * c1 / math.sqrt(c2)
    u = u_star.double().clamp(-u_cap, u_cap)
    a1_t = a1 - u * eps
    A = c1 * c1 - (u * u) * c2
    disc = (u * u) * (c1 * c1 * a2 + c2 * a1_t * a1_t - (u * u) * c2 * a2)
    disc = disc.clamp_min(0.0)
    g_tilde = (-a1_t * c1 + torch.sign(u) * torch.sqrt(disc)) / A
    g_fb64 = g_fallback.double()
    g_lim = 15.0 * torch.sqrt(v_prev + g_fb64 * g_fb64 + 1e-24)
    g_tilde = g_tilde.clamp(-g_lim, g_lim)

    has_v = a2 > 1e-28
    ok = has_v & torch.isfinite(g_tilde)
    param.grad.copy_(torch.where(ok, g_tilde, g_fb64).to(param.dtype))

@torch.no_grad()
def hook(model, step: int, ctx: dict, images, support):
    """
    Main entry point. Tunable ablation flags live in ctx.setdefault('cfg', ...):
      - use_inverse_adam (bool, default True)
      - use_sym_stereo   (bool, default True)
      - use_zncc_lock    (bool, default True)
      - kappa_eps_p/qs   (float, default 0.5 / 0.6)
    """
    cfg = ctx.setdefault("cfg", {})
    targets = {}
    def apply(param, target, opt, fallback, use_inverse_adam=True):
        targets[id(param)] = target
        if not cfg.get('direct',False):
            _rewrite_grad_for_adam(param,target,opt,fallback,use_inverse_adam)
    use_inv = cfg.get("use_inverse_adam", True)
    use_sym = cfg.get("use_sym_stereo", True)
    use_lock = cfg.get("use_zncc_lock", True)
    kappa_p = cfg.get("kappa_eps_p", 0.5)
    kappa_qs = cfg.get("kappa_eps_qs", 0.6)

    dev = model.p.device
    _sync_shadow_topology(model, step, ctx, dev)
    age = ctx["split_age"].float()
    ramp_global = min(1.0, 0.25 + 0.75 * (step / 10.0))
    ramp_birth = (0.30 + 0.70 * (age / 5.0)).clamp(0.30, 1.0)
    ramp_geo = ramp_global * ramp_birth
    cool_lock = max(0.20, min(1.0, 1.0 - 0.80 * ((step - 40.0) / 50.0)))
    w_lock = _compute_binocular_lock(model, images, support, ctx) if use_lock else torch.zeros_like(ramp_geo)
    if model.p.grad is not None:
        gp = model.p.grad
        gu, gv, gd = gp.unbind(1)
        b1, b2, _ = _find_adam_hyper(model.opt, model.p)

        if use_sym:
            g_L = gu + gd
            agree_depth = (g_L * gd) > 0.0
            g_sym = torch.stack((gu, gv, 0.5 * gu + gd), dim=1)
        else:
            agree_depth = torch.ones_like(gu, dtype=torch.bool)
            g_sym = gp

        u_raw_sym = _shadow_target_step("p_sym", g_sym, ctx, b1, b2, kappa_p)
        d_gate = 1.0 - 0.50 * w_lock * (~agree_depth).float()
        gamma_d = ramp_geo * (1.0 - w_lock * (1.0 - 0.15 * cool_lock)) * d_gate
        gamma_uv = ramp_geo * (1.0 - w_lock * (1.0 - 0.10 * cool_lock))

        u_um = u_raw_sym[:, 0] * gamma_uv
        u_v = u_raw_sym[:, 1] * gamma_uv
        u_d = u_raw_sym[:, 2] * gamma_d
        if use_sym:
            u_star_p = torch.stack((u_um + 0.5 * u_d, u_v, u_d), dim=1)
            g_fb_p = torch.stack((g_sym[:, 0] * gamma_uv + 0.5 * g_sym[:, 2] * gamma_d,
                                  g_sym[:, 1] * gamma_uv,
                                  g_sym[:, 2] * gamma_d), dim=1)
        else:
            u_star_p = torch.stack((u_um, u_v, u_d), dim=1)
            g_fb_p = torch.stack((gu * gamma_uv, gv * gamma_uv, gd * gamma_d), dim=1)

        apply(model.p, u_star_p, model.opt, g_fb_p, use_inverse_adam=use_inv)
    gamma_qs = (ramp_geo * (1.0 - 0.85 * w_lock * (1.0 - 0.25 * cool_lock)))[:, None]
    if model.q.grad is not None:
        q_hat = F.normalize(model.q, dim=1)
        gq = model.q.grad
        gq_tan = gq - (gq * q_hat).sum(dim=1, keepdim=True) * q_hat
        b1, b2, _ = _find_adam_hyper(model.opt, model.q)
        u_raw_q = _shadow_target_step("q", gq_tan, ctx, b1, b2, kappa_qs)
        u_star_q = u_raw_q * gamma_qs
        u_star_q = u_star_q - (u_star_q * q_hat).sum(dim=1, keepdim=True) * q_hat
        apply(model.q, u_star_q, model.opt, gq_tan * gamma_qs, use_inverse_adam=use_inv)
    if model.s.grad is not None:
        gs = model.s.grad
        b1, b2, _ = _find_adam_hyper(model.opt, model.s)
        u_raw_s = _shadow_target_step("s", gs, ctx, b1, b2, kappa_qs)
        apply(model.s, u_raw_s * gamma_qs, model.opt, gs * gamma_qs, use_inverse_adam=use_inv)
    if model.a.grad is not None:
        sat = (model.a.abs() > 4.0).float() * w_lock[:, None]
        if sat.any():
            b1, b2, _ = _find_adam_hyper(model.opt, model.a)
            u_raw_a = _shadow_target_step("a", model.a.grad, ctx, b1, b2, 0.25)
            gamma_a = 1.0 - 0.70 * sat
            apply(model.a, u_raw_a * gamma_a, model.opt, model.a.grad * gamma_a, use_inverse_adam=use_inv)

    ctx["split_age"].add_(1)
    ctx["last_lock_mean"] = float(w_lock.mean().item())
    return targets
