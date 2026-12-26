"""E020 CSPICE adapter. No kernel access on import or in the public manifest check."""
from contextlib import contextmanager
import csv
import io
from pathlib import Path

from .recipes import require, fingerprint

ORBIT = Path(__file__).resolve().parent.parent/"eimmart_orbit"
INPUTS_SHA = "3cfceabfe66f7a20c9121eb679b54e7cd4ec915a781feaa52189610302e616b7"
WINDOWS_SHA = "3b1a2b0ba60d60e918ba1c5877079493eba73f2f4e13979befc5b90fc7ea8fac"
OPTIONS = dict(solution="grail", timing="pds3", bus="v02", head="v07", engine="cspice")


def selected(blob):
    """Return the names of the 4 labels and 12 kernels; never open the named objects."""
    require(fingerprint(blob.replace(b"\r\n", b"\n")) == INPUTS_SHA, "changed E020 inputs")
    rows = list(csv.DictReader(io.StringIO(blob.decode("utf8"))))
    need = {"both", "grail", "v02", "v07"}
    keep = [r for r in rows if r["solution"] in need]
    require(len(rows) == len({r["file"] for r in rows}) == 19 and len(keep) == 16
            and {r["solution"] for r in keep} == need, "E020 input inventory")
    labels = tuple(r["file"] for r in keep if r["kind"] == "label")
    kernels = tuple(r["file"] for r in keep if r["kind"] != "label")
    require(len(labels) == 4 and len(kernels) == 12 and kernels[-3:] ==
            ("lro_sm_25_grgm900c_l600.bsp", "lrolc_2012213_2012245_v07.bc", "e020_v02.bc"),
            "wrong GRAIL/head/bus selection")
    return labels, kernels


@contextmanager
def checked_pair(rt, spice, validate):
    """Require an empty caller pool, 12 loaded kernels in the context and 0 on exit."""
    require(spice.ktotal("ALL") == 0, "nonempty initial CSPICE pool")
    try:
        with rt.pair(**OPTIONS) as cams:
            require(cams.model.sp is spice and spice.ktotal("ALL") == 12, "E020 loaded kernel count")
            validate(rt, cams)
            try:
                yield cams
            finally:
                require(spice.ktotal("ALL") == 12, "kernel pool changed during generation")
    finally:
        # Only the native orbit context owns cleanup. Do not mask a leak by clearing it here.
        require(spice.ktotal("ALL") == 0, "E020 CSPICE pool not cleared")
