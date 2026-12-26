"""R108 after disclosure. Rebuild the public E025 simulation in new scratch space."""
import hashlib
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PUBLIC = ROOT / "06_实验与结果/replication/E025"
PINS = {
    "freeze": "a71cb754010a7428d43c4aeef88ba36aa68faa222f086b7917bdd57984df0806",
    "commitment": "68f8866535b04d8b7a2d5ba22ee6f249752b6e0d31728e06a8a78543196e5262",
    "input": "b36492a3c048216d1666b146e0217b3e451ee893fd9ac120241d95031de9eeb2",
    "prediction": "a4e2b47eef0bff887bb79a0332d39e513987777f2b6f22ac985f97d5f9f39466",
    "reveal": "410cf3f53835fe9788a71ec9460f0f247294cf14b8bb012338ad2be156070dee",
}
AUDIT = "cd416ed9eab23c9c8c1ac8b20770c1edff189c196609d44e1e48ee5e2fadb363"


def need(test, reason):
    if not test:
        raise ValueError(reason)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def checkpath(path):
    need(not path.is_symlink() and not path.is_junction() and path.resolve() == path, path)
    return path


def setup(tag):
    need(sys.flags.isolated and sys.dont_write_bytecode and sys.flags.utf8_mode, "use -I -B -X utf8")
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                "OMP_THREAD_LIMIT", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    need(re.fullmatch("[a-z0-9]{1,16}", tag), "use a new short alphanumeric tag")
    for name, pin in PINS.items():
        need(digest((PUBLIC / (name+".json")).read_bytes()) == pin, name)
    need(digest((HERE/"audit.py").read_bytes()) == AUDIT, "development checker changed")
    scratch = checkpath(ROOT/"local")
    return checkpath(scratch/("r108-e025-"+tag))


def rebuild(tag):
    folder = setup(tag)
    folder.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(PUBLIC))
    import custody25
    custody25.replay(folder, False)  # discard returned grades; compare only after our independent tally
    for key in PINS:
        if key != "freeze":
            need((folder/(key+".json")).read_bytes() == (PUBLIC/(key+".json")).read_bytes(), key)
    print("public replay matched", tag, PINS["prediction"])


if __name__ == "__main__":
    need(len(sys.argv) == 2, "rebuild.py NEW_TAG")
    rebuild(sys.argv[1])
