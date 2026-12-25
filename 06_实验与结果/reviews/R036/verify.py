"""Independent R036 replay. No files from the reviewed implementation are imported."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys

import audit
import edge
import world
import mismatch


def main():
    with redirect_stdout(StringIO()) as out:
        print("R036 independent checks")
        print("strip: z, common, separate, grouped, long-update strict area")
        print("grid: z, common, separate, grouped, grouped with conditional mass")
        print("gain: z in cm, update in m, point, area mean, strict area")
        audit.main()
        edge.main()
        world.main()
        mismatch.flat(audit.Q('.001'), 1-audit.Q('.657')/audit.MC)
        mismatch.flat(audit.Q('.0071'), audit.Q('.001'))
        mismatch.shift()
    data = out.getvalue().encode("ascii")
    record = Path(__file__).with_name("independent.txt")
    if sys.argv[1:] == ["--save-once"]:
        with record.open("xb") as stream:
            stream.write(data)
    elif sys.argv[1:]:
        raise ValueError("Unexpected command-line arguments")
    assert data == record.read_bytes().replace(b"\r\n", b"\n")
    print("R036 passed. Matched", len(data.splitlines()), "lines.")


if __name__ == "__main__":
    main()
