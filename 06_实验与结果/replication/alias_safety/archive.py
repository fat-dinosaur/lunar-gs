"""Only the previous affine replication and its numerical dependencies."""
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent
PARENT = BASE.parent/"alias_challenge"
sys.path.insert(0, str(PARENT))

from search import gate, search
from affine import Camera, detector
from predict import checksum, sources as parent_sources
from shift_consensus import fit_consensus
