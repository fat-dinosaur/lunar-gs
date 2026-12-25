import sys
import pytest
from lunargs.records import EX, config, verify_record


@pytest.mark.parametrize("study",["E009","E010"])
def test_paired_archive(study, tmp_path):
    sys.path.insert(0,str(EX/"replication"))
    try:
        from paired_archive import replay, roles
        cfg = config(study)
        rows, report = replay(cfg,tmp_path)
        with pytest.raises(ValueError):
            roles(cfg,[1701],[9])
    finally:
        sys.path.pop(0)
    assert len(rows)==verify_record(EX/"records"/study)["rows"]
    if study=="E009":
        assert report["successes"]==0 and report["complete"]==40
        assert sum("marginal_L" in r["failure"].split("|") for r in rows)==39
    else:
        assert [report["tests"][h]["success"] for h in ("H1","H2","H3","H4")]==[96,96,96,0]
        assert all(d["worse"]==96 for d in report["contrasts"].values())
