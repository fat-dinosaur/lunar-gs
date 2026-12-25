"""Image-only interface to jackson_pair. No disk, simulation config, or scoring imports."""
import numpy as np

PIDS = ("M1112885551RC", "M1112899753RC")
METHODS = ("plane", "stereo", "prior", "gs", "inverse", "joint",
           "traditional", "p_direct", "p_gs", "p_inverse")


def inputs(image, jp):
    """Caller authenticates the file and station. Accept an np.load(..., allow_pickle=False) mapping."""
    if (jp.PIDS != PIDS or jp.METHODS != METHODS or jp.N != 129 or jp.SPACING != 1.5):
        raise ValueError("not the E014 ten-method interface")
    if len(image) != 5 or set(image) != {"if_image", "line0", "pid", "lon_E", "lat_N"}:
        raise ValueError("only the five image fields are allowed")
    ids, lines = image["pid"], image["line0"]
    if (ids.shape != (2,) or ids.dtype.kind != "U" or tuple(ids) != PIDS
            or lines.shape != (2,) or lines.dtype != np.int32 or not ((0 <= lines) & (lines <= 51824)).all()):
        raise ValueError("unrecognized scene order or line origins")
    lon, lat = image["lon_E"], image["lat_N"]
    if (any(x.shape != () or x.dtype != np.float64 for x in (lon, lat))
            or not (0 <= lon < 360 and -90 < lat < 90)):
        raise ValueError("invalid station angles")
    a = image["if_image"]
    if (np.ma.isMaskedArray(a) or a.shape != (2,400,5064) or a.dtype != np.float32 or
            not np.isnan(a[:,:,:24]).all() or not np.isnan(a[:,:,5024:]).all() or
            not np.isfinite(a[:,:,24:5024]).all()):
        raise ValueError("invalid synthetic detector support")
    return float(lon), float(lat), tuple(jp.Strip(x,int(y)) for x,y in zip(a,lines,strict=True))
