"""Post-notice static proof. Git source AST and filename sets only, no disk fixture."""
import ast
import csv
import io
from pathlib import Path

from commitments import A, D, P, S, REV, objects, sha, encode, need

KEEPER = "411c75d4ea2e1b737aa1ab6463e9c1b9cf85374a"
ORIGINAL = "e3b2f2580ecc26a945fa930c04e88c6c45177fcd"
C = D+"next_rdr/"
CONTRACT = A+"jackson_image/contract.py"
ORIG = S+"one_delivery.py"
SUPP = P+"delivery14.py"


def line(tree, snippet):
    """Match a complete AST statement or expression, never execute it."""
    node = ast.parse(snippet).body[0]
    expected = node.value if isinstance(node, ast.Expr) else node
    matches = [n.lineno for n in ast.walk(tree) if ast.dump(n) == ast.dump(expected)]
    need(len(matches) == 1, (snippet, matches))
    return matches[0]


def function(tree, name):
    return next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)


def order(source):
    tree = ast.parse(source)
    grant = function(tree, "deliver")
    batch = function(tree, "read_once")
    need(not any(isinstance(n, (ast.Try, ast.TryStar)) for n in ast.walk(tree)), "exception handling")
    steps = [
        line(grant, 'require(not READINGS.exists() and not CLAIM.exists(),"forbidden duplicate")'),
        line(grant, "published_set(args.signed,[FREEZE,APPROVAL,TRIAL])"),
        line(grant, "trial==rehearse(rows)"),
        line(grant, "_,eligible,order,_=observations(rows)"),
        line(grant, 'clean(CLAIM).open("xb")'),
        line(grant, 'require(f.write(state)==len(state),"failed claim")'),
        line(grant, "f.flush()"),
        line(grant, "os.fsync(f.fileno())"),
        line(grant, 'require(CLAIM.read_bytes()==state,"incomplete claim")'),
        line(grant, "prepared=extract(read_once(args.packet_dir),eligible)"),
        line(grant, "_,why=references(order,eligible,prepared)"),
        line(grant, "put(READINGS,encode(receipt))"),
    ]
    checks = [line(batch, 'folder=clean(folder)'), line(batch, 'items=list(csv.DictReader(f))'),
              line(batch, 'inventory(folder,[r["file"] for r in items])'),
              line(batch, "packet={}"),
              next(n.lineno for n in batch.body if isinstance(n, ast.For)),
              line(batch, "raw=item.read_bytes()")]
    need(steps == sorted(steps) and checks == sorted(checks), "program order")
    return dict(delivery_lines=steps, intake_lines=checks)


def main():
    paths = [C+n for n in ("archive.py", "archive_index.py", "archive.csv", "archive_plan.csv")]
    src = objects(paths+[CONTRACT, ORIG, SUPP])
    for revision, names in ((KEEPER, paths), (ORIGINAL, [CONTRACT, ORIG])):
        need(objects(names, revision) == {n: src[n] for n in names}, "historical drift")
    writer, index, gate = [ast.parse(src[n]) for n in (paths[0], paths[1], CONTRACT)]
    writer_lines = [
        line(writer, 'LOG = CACHE / "journal.jsonl"'),
        line(writer, 'self.window + ".bin"'),
        line(writer, "path = CACHE / name"),
        line(writer, 'local_file(LOG.name).open("a", encoding="ascii")'),
        line(function(writer, "verify"), "path = local_file(job.filename)"),
    ]
    keeper_line = line(function(index, "rebuild"),
                       "{x.name for x in CACHE.iterdir()} == {LOG.name, *(job.filename for job in jobs)}")
    strict_line = line(function(gate, "inventory"),
                       "path.is_dir() and {p.name for p in path.iterdir()} == set(names)")
    controls = {k: order(src[k]) for k in (ORIG, SUPP)}
    plan, published = [[r["file"] for r in csv.DictReader(io.StringIO(src[n].decode("ascii")))]
                       for n in (paths[3], paths[2])]
    need(len(plan) == len(set(plan)) == 436 and plan == published
         and all(n.endswith(".bin") for n in plan), "packet design")
    # Names are strings. No real or synthetic packet files are touched.
    required = set(published)
    custody = set(plan) | {"journal.jsonl"}
    need(custody-required == {"journal.jsonl"} and not required-custody, "counterexample")
    tests = {}
    for tag, names, expected in (
            ("bins_only", required, (False, True)),
            ("bins_and_journal", custody, (True, False)),
            ("unlisted_entry", custody | {"artificial.txt"}, (False, False)),
            ("one_missing_plus_journal", custody-{plan[0]}, (False, False))):
        result = (names == custody, names == required)
        need(result == expected, tag)
        tests[tag] = dict(count=len(names), custody_names=result[0], delivery_names=result[1])
    report = dict(revision=REV, custody_revision=KEEPER, original_revision=ORIGINAL,
                  sha256={k: sha(raw) for k, raw in src.items()},
                  writer_lines=writer_lines, custody_equality_line=keeper_line,
                  inventory_equality_line=strict_line, controller_order=controls, names_only=tests,
                  common_valid_directory=False, difference=sorted(custody-required))
    raw = encode(report)
    path = Path(__file__).with_name("interface.json")
    if not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    need(path.read_bytes() == raw, "evidence changed")
    print("interface.json", sha(raw))
    print(encode(report).decode())


if __name__ == "__main__":
    main()
