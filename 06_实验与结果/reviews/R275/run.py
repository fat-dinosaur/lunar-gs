"""Run from this directory. Default: verify committed results, --create: write only missing."""
from pathlib import Path
from hashlib import sha256
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tables import Bench, HERE, require
import support, effects, reference, spatial, tipping, addresses


def main():
    require(sys.argv[1:] in ([],["--create"]), "usage: run.py [--create]")
    b = Bench()
    print(sum(map(len,b.rows.values())), "trial rows checked")
    for module in (support, effects, reference, spatial, tipping, addresses):
        for name,text in module.run(b).items():
            dest = HERE/name
            if len(sys.argv)>1 and not dest.exists():
                with dest.open("x",encoding="utf-8",newline="") as f:
                    f.write(text)
            require(dest.read_text(encoding="utf-8")==text,name)
            print(name,len(text.splitlines()),sha256(text.encode()).hexdigest()[:16])


if __name__=="__main__":
    main()
