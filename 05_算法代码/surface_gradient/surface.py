"""Single-sheet slit renderer. No oracle, optimizer, labels or velocities in the model."""
from dataclasses import dataclass
import math

import torch


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def gaussian_axis(coord, origin, pitch, count, sigma=.7):
    """Weighted linear regression evaluated at a fixed query; four nodes per axis."""
    index = (coord-origin)/pitch
    ids = torch.floor(index).long()[:, None]+torch.arange(-1, 3, device=coord.device)
    require(int(ids.min()) >= 0 and int(ids.max()) < count, "incomplete Gaussian stencil")
    r = ids-index[:, None]
    kernel = torch.exp(-.5*(r/sigma)**2)
    m0, m1, m2 = ((kernel*r**k).sum(1, keepdim=True) for k in range(3))
    denom = m0*m2-m1*m1
    require(bool((denom > 1.e-10).all()), "singular moment fit")
    weights = kernel*(m2-m1*r)/denom
    return ids, weights, pitch*r


@dataclass(frozen=True)
class Transect:
    """Sampling map independent of material and terrain. Reuse across iterations."""
    u: torch.Tensor
    ids: torch.Tensor
    weights: torch.Tensor
    shape: tuple
    moment2: float
    moment_error: float
    max_l1: float

    def sample(self, grid):
        require(grid.shape == self.shape and grid.dtype == self.u.dtype
                and grid.device == self.u.device, "grid does not match precomputed transect")
        values = grid.reshape(-1)[self.ids]
        center = values[:, 5:6]
        # Constant-preserving evaluation, including for finite precision.
        return center[:, 0]+(self.weights*(values-center)).sum(1)


def transect(u, *, azimuth_deg, offset, pitch, shape, origin=(-10., -10.), sigma=.7):
    """World xy lattice. u in the direction (cos azimuth, sin azimuth)."""
    require(u.ndim == 1 and pitch > 0 and sigma > 0, "invalid sampling arguments")
    theta = math.radians(azimuth_deg)
    co, si = math.cos(theta), math.sin(theta)
    x, y = u*co-offset*si, u*si+offset*co
    ix, wx, rx = gaussian_axis(x, origin[0], pitch, shape[1], sigma)
    iy, wy, ry = gaussian_axis(y, origin[1], pitch, shape[0], sigma)
    ids = (iy[:, :, None]*shape[1]+ix[:, None, :]).flatten(1)
    weights = (wy[:, :, None]*wx[:, None, :]).flatten(1)
    dx = rx[:, None, :].expand(-1, 4, -1).flatten(1)
    dy = ry[:, :, None].expand(-1, -1, 4).flatten(1)
    m2 = (weights.abs()*(dx*dx+dy*dy)).sum(1)
    errors = [weights.sum(1)-1., (weights*dx).sum(1), (weights*dy).sum(1)]
    return Transect(u, ids, weights, tuple(shape), float(m2.max()),
                    float(torch.stack(errors).abs().max()), float(weights.abs().sum(1).max()))


def first_moment(r):
    """Mean material-coordinate fraction in a projectively mapped linear cell."""
    # (1+r)log(1+r)-r divided by r^2. Series avoids cancellation at equal depths.
    small = r.abs() <= .0625
    safe = torch.where(small, torch.ones_like(r), r)
    ordinary = ((1.+safe)*torch.log1p(safe)-safe)/safe.square()
    polynomial = torch.zeros_like(r)
    for k in range(12, -1, -1):
        polynomial = polynomial*r + (-1.)**k/((k+1)*(k+2))
    return torch.where(small, polynomial, ordinary)


def projected_line(u, height, color, edges, *, s, H=30., focal=None):
    """Exact projected integration of a linear height/material graph on fixed u knots.

    One output per adjacent edge pair. Heights and material are tensors [n].
    Positive projection and complete coverage are required. Unknown visibility fails.
    """
    require(u.ndim == height.ndim == color.ndim == edges.ndim == 1 and
            len(u) == len(height) == len(color) >= 2 and len(edges) >= 2, "line shape")
    require(H > 0 and (focal is None or focal > 0), "camera")
    scale = H*(1.+s*s)
    f = scale if focal is None else focal
    depth = scale+s*u-height
    require(bool((depth > 0).all()), "behind camera")
    p = f*(u+s*height)/depth
    require(bool((p.diff() > 0.).all() and (u.diff() > 0.).all()), "folded or unsorted sheet")
    require(bool((edges.diff() > 0.).all() and edges[0] > p[0] and edges[-1] < p[-1]),
            "slit not fully covered")

    # Preintegrate whole cells, then evaluate only one fractional cell per edge.
    j = torch.searchsorted(p.detach(), edges.detach(), right=True)-1
    lam = (edges-p[j])/(p[j+1]-p[j])
    fraction = lam*depth[j]/((1.-lam)*depth[j+1]+lam*depth[j])
    ratio = depth.diff()/depth[:-1]
    anchor = color[len(color)//2]
    c = color-anchor
    dc = c.diff()
    cell = p.diff()*(c[:-1]+dc*first_moment(ratio))
    prefix = torch.cat((cell.new_zeros(1), cell.cumsum(0)))
    partial = (edges-p[j])*(c[j]+fraction*dc[j]*first_moment(ratio[j]*fraction))
    return anchor+(prefix[j]+partial).diff()/edges.diff()


def render(mapping, height, color, edges, *, s, H=30., focal=None):
    """Image from discrete height and material only. Differentiable in both grids."""
    return projected_line(mapping.u, mapping.sample(height), mapping.sample(color), edges,
                          s=s, H=H, focal=focal)
