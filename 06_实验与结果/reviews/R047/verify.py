"""Replay R047 serially; compare tiny decimal exponents without converting to float."""
from contextlib import redirect_stdout
from decimal import Decimal, InvalidOperation
from io import StringIO
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent


def comparable(left, right, fuzzy):
    if left == right:
        return True
    try:
        a, b = Decimal(left), Decimal(right)
    except InvalidOperation:
        return False
    if not a.is_finite() or not b.is_finite():
        return False
    if fuzzy and max(abs(a),abs(b)) < Decimal("1e-10"):
        return True
    return abs(a-b) <= Decimal("1e-7") * abs(b)


def main():
    for name in ("feasibility", "transition", "decimal_check", "rejections", "spectrum"):
        output = StringIO()
        with redirect_stdout(output):
            runpy.run_path(str(HERE / f"{name}.py"), run_name="__main__")
        lines = output.getvalue().splitlines()
        expected = (HERE / f"{name}.txt").read_text(encoding="utf-8").splitlines()
        for i, (lhs, rhs) in enumerate(zip(lines, expected, strict=True), 1):
            for k, (a, b) in enumerate(zip(lhs.split(), rhs.split(), strict=True)):
                # Only the symmetry-cancelled bias term is compared absolutely.
                fuzzy = name == "spectrum" and rhs.startswith("pair ") and k == len(rhs.split())-3
                if not comparable(a, b, fuzzy):
                    raise ValueError((name, i, k, a, b))
        print("verified", name, len(lines), flush=True)


if __name__ == "__main__":
    main()
