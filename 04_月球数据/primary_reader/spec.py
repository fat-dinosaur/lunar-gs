"""Fixed identities for the two 2012 primary A CDRs. No file access at import."""
from dataclasses import dataclass
from types import MappingProxyType


LINES, SAMPLES = 52_224, 5_064
ARRAY_OFFSET = 5_064
LINE_BYTES = 2 * SAMPLES
FILE_BYTES = ARRAY_OFFSET + LINE_BYTES * LINES
SCALE = 3.05185094759972e-05  # literal PDS4 Element_Array/scaling_factor
VALID_MIN = -32752
SPECIAL = MappingProxyType({
    -32768: "missing_constant",
    -32767: "low_representation_saturation",
    -32766: "low_instrument_saturation",
    -32765: "high_instrument_saturation",
    -32764: "high_representation_saturation",
})
# Zero-based native sample centres, exclusive right edges. See README for provenance.
CAMERA = (24, 5024)
IMAGING = (25, 5021)
INTERIOR = (26, 5018)
BASE = ("https://pds.mcp.nasa.gov/data/store/img/lunar_reconnaissance_orbiter/"
        "pds4/lroc/lro-l-lroc-3-cdr/LROLRC_1011/DATA/SCI/2012101/NAC/")


@dataclass(frozen=True)
class Scene:
    pid: str
    source_id: str
    orbit: int
    exposure_code: int
    exposure_ms: str
    clock_pre: str
    clock_start: str
    clock_stop: str
    start: str
    stop: str
    xml_bytes: int
    xml_sha256: str
    header_sha256: str
    declared_md5: str

    @property
    def xml_url(self):
        return BASE + self.pid + ".xml"

    @property
    def img_url(self):
        return BASE + self.pid + ".IMG"

    @property
    def period(self):
        """Project timing convention from repeat_geometry/runtime.py, in seconds."""
        return float(self.exposure_ms) * 1.e-3 * (1. + .0045)


_A = (
    Scene("M188670665RC", "nacr00093d7f", 12862, 4, "0.37173333333333336",
          "1/355724197:18415", "1/355724197:43473", "1/355724217:10754",
          "2012-04-10T04:16:37.673000Z", "2012-04-10T04:16:57.174000Z", 13217,
          "6628ac8627ceea3bd6081845acb1b0a5177e227ffb6bc8bf3fb9c6dd76830047",
          "5b92f89d45602a858d4107d152e79a0a039e0337a2d5c28a178d12bdc3209e4d",
          "4ebaf690a239df0d0ee35c8440f5131f"),
    Scene("M188684964RC", "nacr00093d7e", 12864, 5, "0.38026666666666675",
          "1/355738496:40370", "1/355738497:00468", "1/355738516:62623",
          "2012-04-10T08:14:57.018000Z", "2012-04-10T08:15:16.966000Z", 13218,
          "0a898cf16a3fbf0cb9515cbf4a51d64842c007e433f605358686bbafe71670dc",
          "76b5fb9c17abdcec1f46e6ab7b6cb5fa321c8ad1b76e8bfb6ec0c0cd12c806aa",
          "860c6ae243728507ad7fe549e5699286"),
)
SCENES = MappingProxyType({s.pid: s for s in _A})
PIDS = tuple(SCENES)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def scene(pid):
    require(isinstance(pid, str) and pid in SCENES, "only the two primary A CDRs are allowed")
    return SCENES[pid]
