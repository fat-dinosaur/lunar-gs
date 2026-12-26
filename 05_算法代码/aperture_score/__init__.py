"""E022 aggregate scoring, pressure diagnostics and pre-publication audit."""
from csv import DictReader
from io import StringIO
import json

from eimmart_score.population import METHODS, ORBITS, PAIRINGS, design, require
from .checks import check_strata, check_stress, check_summary
from .horizontal import _shift, shift_summary
from .inputs import digest, eligibility, encode, metadata, normalize, validate_protocol
from .settle import _channel, _score, channel_summary, score, substitute
from .tables import contrasts, csv_bytes, report

__all__ = ("validate_protocol", "eligibility", "rehearse", "evaluate", "audit", "score",
           "channel_summary", "shift_summary", "METHODS", "ORBITS", "PAIRINGS")

OUTPUTS = ("summary.json", "channel.json", "horizontal.json", "contrasts.csv", "strata.csv",
           "report.md")


def _json(value):
    return encode(value)+b"\n"


def _manifest(files, summary):
    return dict(schema="E022.aperture_score.1", scope=summary["scope"], mode=summary["mode"],
                protocol_sha256=summary["protocol_sha256"], job_sha256=summary["job_sha256"],
                eligible_sha256=summary["eligible_sha256"], eligible_count=summary["eligible_count"],
                receipts_sha256=summary["receipts_sha256"], conclusions=summary["conclusions"],
                stations=364, beams=3374, same=5648, cross=8179, strict_contrasts=10, strata=1352,
                files={k: dict(bytes=len(files[k]), sha256=digest(files[k])) for k in OUTPUTS})


def audit(files, *, expected_sha256=None):
    """Check the complete memory bundle. The controller must independently pin audit.json."""
    require(type(files) is dict and set(files) == {*OUTPUTS, "audit.json"} and
            all(type(v) is bytes and 0 < len(v) < 4_000_000 for v in files.values()), "file set")
    if expected_sha256 is not None:
        require(expected_sha256 == digest(files["audit.json"]), "different audit commitment")
    try:
        manifest = json.loads(files["audit.json"])
        require(files["audit.json"] == _json(manifest), "audit encoding")
        for name in OUTPUTS:
            require(manifest["files"][name] == dict(bytes=len(files[name]), sha256=digest(files[name])),
                    "changed aggregate "+name)
        s, channel, h = (json.loads(files[k]) for k in OUTPUTS[:3])
        require(all(_json(v) == files[k] for k, v in zip(OUTPUTS[:3], (s, channel, h)))
                and manifest == _manifest(files, s) and s["mode"] in ("settlement", "empty", "all"),
                "noncanonical or inconsistent output")
        check_summary(s)
        check_stress(s, channel, h)
        reader = DictReader(StringIO(files["strata.csv"].decode("utf8")), strict=True)
        rows = list(reader)
        require(len(rows) == 1352 and files["strata.csv"] == csv_bytes(rows), "noncanonical strata")
        check_strata(s, rows)
        require(files["contrasts.csv"] == csv_bytes(contrasts(s))
                and files["report.md"] == report(s, channel, h), "display tables changed")
        return manifest
    except (KeyError, TypeError, IndexError, AttributeError, ArithmeticError) as exc:
        raise ValueError("malformed scoring bundle") from exc


def _package(rows, records, tables, extension, mode):
    require(type(extension) is bool, "explicit extension gate required")
    eligible = eligibility(rows)
    before = metadata(rows, eligible)
    clean, refs, why = normalize(rows, records)
    # Verify every station's committed pressure arrays before packaging scores.
    horizontal = _shift(rows, clean, refs, tables)
    summary, strata = _score(rows, clean, extension, eligible, why)
    channel = _channel(rows, clean)
    summary["mode"] = mode
    require(metadata(rows, eligible) == before and all(summary[k] == v for k, v in before.items()),
            "receipts changed during scoring")
    check_summary(summary)
    check_strata(summary, strata)
    check_stress(summary, channel, horizontal)
    files = {"summary.json": _json(summary), "horizontal.json": _json(horizontal),
             "channel.json": _json(channel), "contrasts.csv": csv_bytes(contrasts(summary)),
             "strata.csv": csv_bytes(strata), "report.md": report(summary, channel, horizontal)}
    files["audit.json"] = _json(_manifest(files, summary))
    audit(files)
    return files


def evaluate(rows, records, tables_by_station, *, primary_pass, extension):
    """Accept authenticated in-memory inputs only. No claim, file, packet or image access."""
    require(primary_pass is True, "six-method admission required")
    return _package(rows, records, tables_by_station, extension, "settlement")


def rehearse(rows, tables_by_station, *, extension):
    """Use artificial values in empty and all-allowed cases, no one-shot extraction."""
    eligible = eligibility(rows)
    out = dict(mode="rehearsal_only", **metadata(rows, eligible))
    order = design()[1]
    for mode in ("empty", "all"):
        records = substitute(eligible, order, mode)
        files = _package(rows, records, tables_by_station, extension, mode)
        summary = json.loads(files["summary.json"])
        require(summary["eligible_sha256"] == out["eligible_sha256"]
                and summary["receipts_sha256"] == out["receipts_sha256"], "rehearsal drift")
        result = out[mode] = dict(audit_sha256=digest(files["audit.json"]))
        for key, groups in summary["groups"].items():
            result[key] = {}
            for d in ("common6", "common", "fixed"):
                g = groups[d]
                n = g["available"]
                require(n == (g["predicted"] if mode == "all" else 0), "rehearsal support")
                if not n:
                    require(all(v["mae_m"] is None and v["service5"] == 5
                                for v in g["methods"].values()), "missing service")
                result[key][d] = dict(n=n, coverage=g["coverage"])
    return out
