"""事后定义的跨进程数值复算容差，科学判据仍按登记。"""

import csv


def compare(path, rows):
    with path.open(encoding="utf-8") as f:
        old = list(csv.DictReader(f))
    if len(rows) != len(old):
        raise ValueError(f"{path.name}: row count differs")
    stats = {"value": 0., "fd": 0., "derived": 0.}
    changed, ties = 0, 0
    for i, (ref, row) in enumerate(zip(old, rows), start=2):
        if {k for k, v in ref.items() if v != ""} != row.keys():
            raise ValueError(f"{path.name}:{i} columns differ")
        for k, v in row.items():
            if ref[k] == str(v):
                continue
            changed += 1
            if k in ("worse", "D_worse") and path.stem == "main":
                # Only ties at the numerical floor. Pressure comparisons stay exact.
                field = k.replace("worse", "es")
                if max(abs(row[field]), abs(float(ref[field]))) <= 5.e-14:
                    ties += 1
                    continue
            if isinstance(v, str) or k.startswith("switch") or k.endswith("worse"):
                raise ValueError(f"{path.name}:{i} {k} differs")
            if k.startswith("fd"):
                kind, tol = "fd", 5.e-11
            elif k in ("Bhat0075", "ratio"):
                kind, tol = "derived", 1.e-9 if k == "Bhat0075" else 1.e-4
            else:
                kind, tol = "value", 5.e-14
            delta = abs(float(ref[k]) - v)
            if not delta <= tol:
                raise ValueError(f"{path.name}:{i} {k} changed by {delta}, exceeds {tol}")
            stats[kind] = max(stats[kind], float(delta))
    print(path.name, len(rows), "changed fields", changed, "floor ties", ties,
          "max absolute changes", stats)
    if path.stem == "main":
        # Rebuild all registered decisions from the replay. Near-zero logarithmic
        # orders alone are ill-conditioned, so compare classifications exactly.
        from review import checks
        with path.with_name("checks.csv").open(encoding="utf-8") as f:
            expected = list(csv.DictReader(f))
        count = 0
        for ref, row in zip(expected, checks(rows), strict=True):
            for k in ("scene", "point", "mode", "method", "part", "test4",
                      "witness", "coef_ok_s", "coef_ok_0"):
                if ref[k] != str(row.get(k, "")):
                    raise ValueError(f"changed registered decision {k}: {row}")
            count += 1
        print(count, "decision rows identical")
