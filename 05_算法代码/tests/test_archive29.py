"""E029 uses no kernels for its public paired table checks."""
from pathlib import Path
import subprocess
import sys


def test_paired_rescore():
    root=Path(__file__).resolve().parents[2]
    # No output or Git metadata needed in a source checkout.
    subprocess.run([sys.executable,"-I","-B","-X","utf8","-c",
        "from pathlib import Path\n"
        "import runpy\n"
        "ns=runpy.run_path('06_实验与结果/replication/E029/archive29.py')\n"
        "r=ns['records']\n"
        "cfg=r.config('E029')\n"
        "record=r.verify_record(ns['DATA'])\n"
        "assert ns['inputs'](cfg)==record['inputs']\n"
        "rows,s=ns['score'](cfg)\n"
        "assert len(rows)==record['rows']==8 and s['split']=='development'\n"
        "r.close_tree(r.read_json(ns['DATA']/'summary.json'),s,atol=1e-10,rtol=1e-10)\n"],
        cwd=root,check=True)
    subprocess.run([sys.executable,"-I","-B","-X","utf8","05_算法代码/pit_inverse/test_compare.py"],
                   cwd=root,check=True)
