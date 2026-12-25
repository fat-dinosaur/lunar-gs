"""Row-separable normalized splatting. No supervision, target or optimized parameters."""
from copy import copy
import torch
import torch.nn.functional as F


def before_psf(cam):
    # The original Layers always convolves. Use an identity PSF on a shallow copy.
    bare = copy(cam)
    bare.radius = 0
    bare.psf = cam.psf.new_ones(1, 1, 1, 1)
    return bare


def row_camera(cam):
    bare = before_psf(cam)
    bare.vertical = cam.vertical.new_tensor([0., 0., 1., 0., 0.])[None, None, :, None]
    return bare


def detector(cam, image):
    return F.conv2d(F.pad(image[:, None], (cam.radius,)*4, mode="replicate"), cam.psf)[:, 0]


def material(cam, gray):
    k = cam.vertical
    p = (k.shape[-2]//2, 0)
    values = F.conv2d(gray[None, None], k, padding=p)
    mass = F.conv2d(torch.ones_like(gray[None, None]), k, padding=p)
    return (values/mass)[0, 0]


class RowSplat:
    """Use the same forward horizontal deposits and visibility logic within each row.

    Subtract the row's center brightness before rendering. This makes a constant
    row exactly black in the residual channel, including empty-support pixels.
    Divide by the matched response to ones for a partition of unity. Outside
    support extend the closer boundary column, then convolve the detector once.
    """
    def __init__(self, cam, layers):
        self.cam = cam
        self.render = layers(row_camera(cam))

    def __call__(self, z, gray, psf=True):
        g = material(self.cam, gray)
        w = g.shape[1]
        ref = g[:, w//2:w//2+1]
        signal = self.render(z, g-ref)
        mass = self.render(z, torch.ones_like(g))
        normalized = ref+signal/mass.clamp_min(1.e-8)
        extension = torch.where(self.cam.q < (w-1)/2, g[:, :1], g[:, -1:])
        value = torch.where(mass > 1.e-8, normalized, extension)
        return detector(self.cam, value) if psf else value
