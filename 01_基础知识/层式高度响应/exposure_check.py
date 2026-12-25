"""Additional robustness check with the public default per-view affine exposure."""
from shear_check import run as shear


def compare(shared):
    separate = shear(affine=True)
    if shared["valid_count"] != separate["valid_count"]:
        raise ArithmeticError("support count changed")
    data = {"zero_rms_m": separate["zero_rms_m"]}
    for a in ("0.75", "3.0"):
        data[a] = {}
        for m in separate["zero_rms_m"]:
            new = separate[a][m]
            old = shared[a][m]
            keys = ("mae_plus_m", "mae_minus_m")
            data[a][m] = dict(gap_plus_m=new["gap_plus_m"], gap_minus_m=new["gap_minus_m"],
                              max_mae_change_m=max(abs(new[k]-old[k]) for k in keys))
    return data
