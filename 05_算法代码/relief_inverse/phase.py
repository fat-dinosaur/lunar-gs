"""Analytic phase diagnostics. Pure translated textures, no optimization prior."""
import numpy as np
import torch

from relief_inverse import relief_inverse as inv


def _texture(x, y):
    return (.48+.08*torch.cos(1.1*x+.39*y)+.055*torch.sin(.47*x-1.35*y)
            +.04*torch.sin(2.24*x+.35*y)+.05*torch.cos(.62*x-1.7*y))


def phase_rows():
    # Projective coordinates in pixels. Independent white noise in each
    # detector with sd=.02. The expected *squared* mismatch has a closed
    # form even where high order cardinal interpolation has negative taps.
    sigma = .02
    axis = torch.arange(37, dtype=torch.float64)-18.
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    pixels = torch.stack((x+18., y+18.), dim=-1)[9:28:3, 9:28:3].reshape(1, -1, 2)
    dh = torch.arange(-100, 101, dtype=torch.float64)*.01
    shifts = pixels.new_tensor([[-.25, -.25], [-.25, .25], [.25, -.25], [.25, .25]])
    rows = []
    for name, s in (("nominal", [[-.3365, -.0024], [.161, .0111]]),
                    ("balanced", [[-.15, -.20], [.15, .20]])):
        slopes = torch.tensor(s, dtype=torch.float64)[:, None, :]
        period = 2./float(torch.linalg.vector_norm(slopes[0]-slopes[1]))
        for phase in range(-16, 17):
            h = phase*period/16
            frames = torch.stack([_texture(x-u*h/2, y-v*h/2) for u, v in s])
            for method in ("linear", "cubic", "sinc", "quad"):
                kernel = "linear" if method == "quad" else method
                cells = ((pixels[:, :, None]+shifts).reshape(1, -1, 2)
                         if method == "quad" else pixels)

                def costs(delta):
                    query = cells[:, None]+slopes[:, None]*(delta+h).view(1, -1, 1, 1)/2
                    value = inv._pull(frames, query.flatten(1, 2), kernel).view(2, len(delta), -1)
                    diff = value[0]-value[1]
                    clean = inv._rho(.5*diff).mean(-1)
                    taps = inv._weights(query, kernel)[1]
                    # Product of 1D squared norms, summed over independent views.
                    variance = sigma**2*taps.square().sum(-1).prod(-1).sum(0)
                    expected = .125*(diff.square()+variance).mean(-1)
                    return clean, expected

                zero = torch.zeros(1, dtype=torch.float64, requires_grad=True)
                grad = torch.autograd.grad(costs(zero)[0], zero)[0].item()
                clean, expected = costs(dh)
                lo = int(clean.argmin())
                noisy = int(expected.argmin())
                rows.append(dict(geometry=name, kernel=method, phase=phase/16,
                                 height_m=h, clean_delta_m=dh[lo].item(),
                                 noisy_quadratic_delta_m=dh[noisy].item(),
                                 clean_derivative_per_m=grad,
                                 at_limit=int(lo in (0, 200) or noisy in (0, 200))))
    return rows
