"""In-memory check of the supplied freeze and summary bytes. No path or data discovery."""
import ast
from types import SimpleNamespace

from frozen import LEGACY, OLD, ROOT, require, sha
from preflight import git


DIGEST = "ae63cb0f4ea61e2831722b46fc4635f757919152c2cbbe876a43f393ae7e4a6e"


def checker(schema):
    """Use inside a configured portable() context, after the job checks are bound."""
    path = OLD+"gate_contract.py"
    raw = git("cat-file","blob",LEGACY+":"+path)
    require(sha(raw)==DIGEST and raw==(ROOT/path).read_bytes(),"legacy gate source")
    tree = ast.parse(raw)
    changed = []
    for node in ast.walk(tree):
        if isinstance(node,ast.Constant) and node.value in ("E014","e014"):
            changed.append(node.value)
            node.value = node.value.replace("014","020")
    require(sorted(changed)==["E014","e014"],"gate identifiers")
    ns = {}
    exec(compile(tree,"<R041 gate with E020 labels>","exec"),ns)
    ns["GATE_SCHEMA"] = schema
    return SimpleNamespace(bind=ns["bind"],tables=ns["TABLES"],fields=ns["FIELDS"])


def bind(lock_raw,summary_raw,job,job_sha256):
    """No following of manifest references. This checks identity and consistency only."""
    from frozen import portable
    from preflight import inventory
    from review import configure
    files,pins,review = inventory()
    with portable(files) as m:
        configure(files,m,pins)
        return checker(review["gate_schema"]).bind(lock_raw,summary_raw,job,job_sha256)
