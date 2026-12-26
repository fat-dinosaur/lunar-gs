"""Public label pins and receive-only RD receipts. No table access."""
from dataclasses import dataclass
from hashlib import sha256
from types import MappingProxyType


@dataclass(frozen=True, slots=True)
class Daily:
    volume: str
    ts_rows: int
    rd_rows: int
    first: int
    last: int
    label_sha256: str
    received_bytes: int
    received_sha256: str


# Order fixed by E007. Byte counts and hashes were measured on the incoming
# stream under PLAN.md, never by opening a local table. Not publisher hashes.
DAYS = MappingProxyType({
    "20080312": Daily("0000", 77885, 77887, 47475, 47527,
                      "93679aeb1b4c8553eb22b7153d425719f1b935de2b157d181da541bf6c8cdea4",
                      12617856, "77f10f25f529ccf3dbd390231bf46c99ceb049d684bf47c13366c072162ec446"),
    "20080629": Daily("0001", 79235, 79235, 70366, 70418,
                      "aa8a0522c8a8c8f940baadcb64e4858c542348916e62ca0bb38aaf3edd2eea3b",
                      12836232, "f96e9675b987e99ea68a5013bfbf74ac16c3fd1e740bc6e9155bb474e86b2b50"),
    "20080326": Daily("0000", 78737, 78738, 16923, 16970,
                      "fb1a46b13507b66b078a331f7fda4a2d0a3d9e0b1f96a21fed0a6cfe196011f6",
                      12755718, "c899eb1f070336b1e0a7f2ec90cb6823d91a5f31a502b35206362f02fd857195"),
})


def label_matches(day: str, label: bytes) -> bool:
    return (day in DAYS and type(label) is bytes and len(label) == 7079
            and sha256(label).hexdigest() == DAYS[day].label_sha256)
