"""Public version checks before any E022 receipt read. No import of the production code."""
import ast

from r63base import GATE, PLAN, PROTO, SCHEMA, blobs, encode, need, parse, sha


REVISION = "8e352a4286f1f914762c966f3ee90750d4b62984"
IMAGE_REV = "4df645844b97d854d446049461aba2309f9e5e0f"
ENGINE_REV = "c216e5e41940837fb7549b0b8e5faa14ff5c593b"
STAGE = "05_算法代码/aperture_stage/"
IMAGE = "05_算法代码/aperture_image/"
ENGINE = "05_算法代码/aperture_pair/"
STAGE_FILES = ("INTERFACE.md","prediction_stage.py","sensor.py","whitelist.json","paired_gate.py")
IMAGE_FILES = ("contract.py","delivery.py","observables.py","predict_track.py")
ENGINE_FILES = ("__init__.py","bindings.py","solver.py","diagnostics.py","target.py",
                "sources.json","camera_sources.json","INTERFACE.md")


def inventory(ref):
    need(REVISION is not None,"E022 source release pending")
    p = ref.old.preflight
    old = parse(ref.files[p.STAGE+"whitelist.json"])
    names = set(old["fixed"])-{ref.old.published.IMAGE+k for k in IMAGE_FILES}
    names.add(p.STAGE+"history.py")
    names = sorted(names)
    new = sorted([*names,PROTO,*(STAGE+k for k in STAGE_FILES),*(IMAGE+k for k in IMAGE_FILES),
                  *(ENGINE+k for k in ENGINE_FILES)])
    need(len(names)==70 and len(new)==88,"source lengths")
    verified = blobs(REVISION,new)
    stage_files = blobs(IMAGE_REV,[k for k in new if k.startswith((STAGE,IMAGE))])
    need(all(verified[k]==v for k,v in stage_files.items()),"published stage")
    engine = blobs(ENGINE_REV,[ENGINE+k for k in ENGINE_FILES])
    need(all(verified[k]==v for k,v in engine.items()),"upstream drift")
    src = {k:sha(verified[k]) for k in new}
    for k in names+[PROTO]:
        need(verified[k]==ref.files[k],"undeclared earlier source change "+k)
    white = STAGE+"whitelist.json"
    expected = dict(ancestry=old["ancestry"],objects=old["objects"],at_freeze=[],inputs=old["inputs"],
                    fixed={k:src[k] for k in names},engine={k:src[k] for k in engine})
    need(verified[white]==encode(expected),"whitelist, dependency, history or asset change")
    stage = verified[STAGE+"prediction_stage.py"]
    for key,value in dict(CODE=STAGE,NAMES=STAGE_FILES,IMAGE=IMAGE,IMAGE_FILES=IMAGE_FILES,
                          ENGINE=ENGINE,ENGINE_FILES=ENGINE_FILES,PINS_SHA=src[white],SCHEMA=SCHEMA,
                          PIDS=tuple(ref.old.frozen.VIEWS),PROTOCOL=PROTO,ARTIFICIAL=GATE,
                          GATE_FIELDS={"summary","summary_sha256","prediction_sha256"}).items():
        need(p.literal(stage,key)==value,"stage constant "+key)
    for key,value in dict(ref.old.published.EXPECTED,SCHEMA=SCHEMA,ARTIFICIAL=GATE,
                          PROTOCOL=PROTO,PROTOCOL_CANONICAL=src[PROTO]).items():
        if key in ("BEAMS","FRAMES","SAME","CROSS"):
            continue
        need(p.literal(verified[IMAGE+"contract.py"],key)==value,"image constant "+key)
    deps = {}
    for path,field,n in (("sources.json","sha256_lf",30),("camera_sources.json","sha256_lf",10),
                         ("sources.json","upstream_sha256_lf",2)):
        links = parse(verified[ENGINE+path])[field]
        need(len(links)==n and all(src.get(k)==v for k,v in links.items()),"engine dependencies")
        deps[path+"/"+field] = len(links)
    # Formulas in the receipt builder and stored-array contract are unchanged.
    for name in ("observables.py","delivery.py"):
        def trees(source):
            return {k:ast.dump(v) for k,v in ref.old.published.functions(source).items()}
        need(trees(ref.files[ref.old.published.IMAGE+name])==trees(verified[IMAGE+name]),
             "changed observable definitions "+name)
    ref.files.update(verified)
    pins = dict(image=REVISION,files=src,inputs=old["inputs"])
    record = dict(study="E022",revision=REVISION,engine=ENGINE_REV,allowlist_sha256=src[white],
                  methods=ref.old.frozen.METHODS,source_count=len(src),asset_count=len(old["inputs"]),
                  sources_sha256=sha(encode(src)),assets_sha256=sha(encode(old["inputs"])),
                  dependencies=deps,protocol=src[PROTO],plan=sha(ref.files[PLAN]),
                  legacy_sources_sha256=sha(encode(ref.lineage)),assets_opened=False,
                  formal_review=False)
    return pins,record
