import sys

from lunargs.records import EX, config, verify_record


def test_offline_e011():
    verify_record(EX/"records/E011")
    sys.path.insert(0, str(EX/"replication/E011"))
    try:
        from archive11 import inspect
        table, result, _ = inspect(config("E011"), regenerate=False)
    finally:
        sys.path.pop(0)
    assert len(table)==3072
    for h in ("H1","H2"):
        t = result["tests"][h]
        assert t["qualified"]==64 and t["probability"]==2**-64
        assert t["bonferroni"]==2**-63 and t["reject"]
