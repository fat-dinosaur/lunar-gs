"""Independent E022 admission consistency check. No path lookups, approval or scoring."""
from pathlib import PurePosixPath

from r63base import GATE, PROTO, SCHEMA, encode, need, parse, pin, sha


def count(x,upper=10):
    need(type(x) is int and 0<=x<=upper,"integer population")
    return x


def same(actual,expected,label):
    need(encode(actual)==encode(expected),label)


def fields(obj,names):
    need(type(obj) is dict and set(obj)==set(names.split()),"gate fields")


def summary(report):
    fields(report,"schema split diagnostic n primary qualified qualified10 extension_losses dangerous "
           "identities domains paired_pass paired_pass10 proceed extension_pass prediction_sha256 arms artifacts")
    need(report["schema"]==GATE and report["split"]=="test"
         and report["primary"]=="common6" and report["diagnostic"] is False
         and report["proceed"] is True,"test gate")
    pin(report["prediction_sha256"])
    artifacts = report["artifacts"]
    need(set(artifacts)=={"pairs","matched"},"paired tables")
    for value in artifacts.values():
        pin(value)
    identity = report["identities"]
    fields(identity,"both_chosen chosen_equal status_equal sparse_equal")
    for k in ("both_chosen","chosen_equal","status_equal"):
        need(count(identity[k])==10,"missing or changed peak / status")
    count(identity["sparse_equal"])
    arms = report["arms"]
    need(set(arms)=={"old","new"},"arm identity")
    counters = "n rejected dangerous qualified qualified10 extension_losses"
    for name,engine in (("old","eimmart_pair"),("new","aperture_pair")):
        arm = arms[name]
        fields(arm,"arm engine schema split groups prediction_sha256 summary_sha256 "+counters)
        groups = arm["groups"]
        need(arm["schema"]==GATE and arm["split"]=="test" and arm["engine"]==engine and
             arm["arm"]==name and set(groups)=={"a","b"},"arm or group")
        need(arm["summary_sha256"]==sha(encode({k:v for k,v in arm.items() if k!="summary_sha256"})),
             "arm summary digest")
        for x in [arm,*groups.values()]:
            if x is not arm:
                fields(x,"prediction_sha256 summary_sha256 "+counters)
            pin(x["prediction_sha256"])
            pin(x["summary_sha256"])
            n,bad,danger,six,ten,lost = (count(x[k]) for k in counters.split())
            need(n==(10 if x is arm else 5) and not danger and ten<=six<=n-bad
                 and lost==six-ten,"arm counts")
        need(all(arm[k]==sum(row[k] for row in groups.values()) for k in counters.split()),"group totals")
    for k in ("a","b"):
        need(arms["new"]["groups"][k]["rejected"]==arms["old"]["groups"][k]["rejected"],
             "paired status totals")
    for k in counters.split():
        if k!="rejected":
            need(count(report[k])==arms["new"][k],"overall "+k)
    groups = arms["new"]["groups"]
    need(set(report["domains"])=={"common6","common"},"incomplete comparison")
    decision = {}
    for key,field,mark in (("common6","qualified","paired_pass"),("common","qualified10","paired_pass10")):
        domain = report["domains"][key]
        fields(domain,"strict equal decreased new_by_group new_total quota_pass paired_pass")
        increase,equal,loss = (count(domain[k]) for k in ("strict","equal","decreased"))
        need(increase+equal+loss==10,"coverage partition")
        expected = {k:row[field] for k,row in groups.items()}
        same(domain["new_by_group"],expected,"domain counts")
        need(count(domain["new_total"])==sum(expected.values()),"domain total")
        quota = sum(expected.values())>=9 and min(expected.values())>=4
        paired = increase>=9 and loss==0
        need(domain["quota_pass"] is quota and domain["paired_pass"] is paired
             and report[mark] is paired,"wrong domain decision")
        decision[key] = quota and paired
    need(decision["common6"] and report["extension_pass"] is decision["common"],"admission failed")
    return decision


def paired_counts(summary_raw):
    dom = parse(summary_raw)["domains"]
    rows = [dom[k] for k in ("common6","common")]
    return dict(six=[rows[0]["new_by_group"][k] for k in "ab"],
                ten=[rows[1]["new_by_group"][k] for k in "ab"],
                strict_increases=[r["strict"] for r in rows],decreases=[r["decreased"] for r in rows])


def check_lock(freeze_raw,freeze_sha256,summary_raw,pins):
    need(sha(freeze_raw)==pin(freeze_sha256),"external freeze")
    lock = parse(freeze_raw)
    fields = {"id","prediction","assets_sha256","gate","authorization"}
    need(type(lock) is dict and set(lock) in (fields,fields|{"scoring"}) and lock["id"]=="E022",
         "wrong freeze")
    same(lock["prediction"],pins["files"],"release sources")
    need(lock["assets_sha256"]==sha(encode(pins["inputs"])),"release assets")
    gate = lock["gate"]
    need(set(gate)=={"summary","summary_sha256","prediction_sha256"} and
         gate["summary_sha256"]==sha(summary_raw) and len(summary_raw)<2_000_000,"summary identity")
    path = PurePosixPath(gate["summary"])
    need(path.as_posix()==gate["summary"] and len(path.parts)>=4 and
         path.parts[:2]==("06_实验与结果","replication") and
         (path.parts[2]=="E022" or path.parts[2].startswith("E022_")) and
         path.name=="summary.json" and
         all(p not in ("",".","..","local") and not p.startswith("E020")
             and p==p.rstrip(". ") and not any(x in p for x in "\\:\r\n") for p in path.parts),
         "not a public E022 summary")
    report = parse(summary_raw)
    domains = summary(report)
    need(report["prediction_sha256"]==pin(gate["prediction_sha256"]),"joint seal")
    grant = dict(id="E022",scope="image_run",approved=True,protocol_sha256=pins["files"][PROTO],
                 summary_sha256=gate["summary_sha256"])
    same(lock["authorization"],grant,"image authorization")
    # The independent owner controls the external freeze. This checks only its content.
    return dict(schema=SCHEMA,freeze_sha256=freeze_sha256,prediction=pins["files"],assets=pins["inputs"],
                gate={k:gate[k] for k in ("summary_sha256","prediction_sha256")},
                eligibility=domains,authorization=grant)


def install(ref,pins,expected):
    """E022 has two extra job fields. Check all eight, then reuse the R041 environment rules."""
    m = ref.m
    ref.old.review.configure(ref.files,m,pins)
    legacy = m.identity.check_job
    def check(job,expected_digest):
        need(sha(encode(job))==pin(expected_digest),"external job")
        need(type(job) is dict and set(job)==set(expected)|{"environment"},"job fields")
        same({k:job[k] for k in expected},expected,"job does not match external freeze/gate")
        reduced = {k:v for k,v in job.items() if k not in ("authorization","eligibility")}
        audit = legacy(reduced,sha(encode(reduced)))
        return audit | dict(eligibility=expected["eligibility"],summary_content_checked=True,
                            paired_tables_checked=False,owner_signature_checked=False)
    m.identity.check_job = check
