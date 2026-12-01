from pathlib import Path
import hashlib, json, sys
R=Path(__file__).resolve().parent
LAB=R.parent
PRIOR=LAB/'paired-experts-20261201'
F=PRIOR/'checkout/current/experiments/state-branches'
sys.path.insert(0,str(F))
E=R/'evidence'
def j(p):return json.loads(Path(p).read_bytes())
def put(p,v):Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
def hashfile(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
