"""Compare the five regenerated numerical certificates in memory, without updating them."""
import contextlib
import io
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent


def main():
    for key in ("sharp", "flow", "singleton", "pulse", "centres"):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            runpy.run_path(str(HERE/(key+".py")), run_name="__main__")
        if json.loads(stdout.getvalue()) != json.loads((HERE/(key+".json")).read_text("utf8")):
            raise ArithmeticError("certificate mismatch in "+key)
        print(key, "verified")


if __name__ == "__main__":
    main()
