"""Re-evaluate a saved PC01 certificate and the matching physical witness."""
import json
from pathlib import Path

from decision import decide


if __name__ == "__main__":
    packet = json.loads(Path(__file__).with_name("proof.json").read_text(encoding="utf-8"))
    for step in ("0.4", "0.92"):
        print(step, decide(**packet, initial=0, updated=step))
