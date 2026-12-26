"""Independent E022 audit. Load the fixed public design before the one-shot call."""
from .meter import recount_costs
from .readback import read_records, read_rows
from .reconcile import verify

__all__ = ("recount",)


def recount(rows, records, files):
    """Return only a verified aggregate, or raise ValueError with a fixed stage code."""
    stage = "receipts"
    try:
        spots, eligibility, metadata = read_rows(rows)
        stage = "records"
        refs, reasons = read_records(records, eligibility)
        stage = "settlement"
        groups, strata, audit = recount_costs(spots, refs)
        stage = "report"
        return verify(metadata, reasons, groups, strata, audit, files)
    except Exception:
        # Do not propagate exception arguments, original cause or traceback locals.
        pass
    # Drop all input-dependent references before raising outside the handler.
    rows = records = files = spots = eligibility = metadata = None
    refs = reasons = groups = strata = audit = None
    raise ValueError("R072 rejected " + stage)
