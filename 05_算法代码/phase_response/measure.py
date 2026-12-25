"""Exact sign decomposition on a common, non-adaptive disk and physical height scale."""
from design import D, REGION, array_digest, np, require, rms


def mean(x):
    return float(np.mean(x))


def center(x):
    return x-mean(x)


def mae(x):
    return mean(abs(x))


def response(x, y):
    return float((x @ y)/(y @ y))


def pair(p, u, truth, flat=None):
    odd, even = .5*(u-p), .5*(u+p)
    o, e, h = odd[D], even[D], truth[D]
    r = o-h
    pe, ue = p[D]+h, u[D]-h
    pit, hill = mae(pe), mae(ue)
    b = .5*(pit+hill)
    a = .5*(pit-hill)
    const = mean(e)
    a_const = .5*(mae(const-r)-mae(const+r))
    require(abs(b-mean(np.maximum(abs(e), abs(r)))) < 1.e-12, "absolute identity")
    require(abs(a+mean(np.sign(r*e)*np.minimum(abs(e), abs(r)))) < 1.e-12, "sign identity")
    require(abs(.5*mean(pe*pe+ue*ue)-mean(r*r+e*e)) < 1.e-12, "square identity")
    depth, d = REGION.depth, REGION.depth(truth)
    return dict(pit_m=pit, hill_m=hill, b_m=b, a_m=a, a_const_m=a_const,
                a_space_m=a-a_const, pit_less_e_mean_m=mae(pe-const),
                pit_centered_m=mae(center(pe)), hill_centered_m=mae(center(ue)),
                e_mean_m=const, e_rms_m=rms(e), e_shape_m=rms(center(e)),
                e_vs_flat_m=None if flat is None else rms((even-flat)[D]),
                o_mae_m=mae(r), o_shape_m=mae(center(r)), o_rmse_m=rms(r),
                o_response=response(o, h), o_centered_response=response(center(o), center(h)),
                truth_amplitude_m=-d, pit_depth_m=depth(p), hill_rise_m=-depth(u),
                o_amplitude_m=-depth(odd), o_amplitude_error_m=abs(depth(odd)-d),
                pit_id=array_digest(p), hill_id=array_digest(u))


def plane(z, level):
    err = z[D]-level
    return dict(mae_m=mae(err), rms_m=rms(err), centered_rms_m=rms(center(err)),
                mean_error_m=mean(err), depth_m=REGION.depth(z), prediction_id=array_digest(z))


def difference(left, right):
    return rms((left-right)[D])
