"""Optional first-order CPU PyTorch bridge. Cameras and apertures stay fixed."""
import torch
from torch.autograd.function import once_differentiable

if __package__:
    from .finite import render
else:
    from finite import render


class _Transport(torch.autograd.Function):
    @staticmethod
    def forward(ctx, height, material, x, y, camera, rectangles, diagonal, order):
        if any(t.device.type != "cpu" or t.dtype != torch.float64 for t in (height, material)):
            raise ValueError("use CPU float64 grid tensors")
        out = render(x, y, height.detach().numpy(), material.detach().numpy(), camera, rectangles,
                     diagonal=diagonal, order=order)
        ctx.save_for_backward(torch.from_numpy(out["dh"]), torch.from_numpy(out["dc"]))
        return torch.from_numpy(out["image"])

    @staticmethod
    @once_differentiable
    def backward(ctx, cotangent):
        dh, dc = ctx.saved_tensors
        value = cotangent[:, None, None]
        return (value*dh).sum(0), (value*dc).sum(0), None, None, None, None, None, None


def pixels(x, y, height, material, camera, rectangles, *, diagonal="up", order=6):
    """Differentiate the continuous mesh integral via its weak first variation."""
    return _Transport.apply(height, material, x, y, camera, rectangles, diagonal, order)
