"""Paths and pinned dependencies for the isolated layer-8 acceptance study."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
LAB = ROOT.parent
OLD = LAB/'pair-integration-20261201'
PRE = LAB/'pair-fixed-acceptance-20261202'
CPU = LAB/'pair-meta-20261202'
E = ROOT/'evidence'
PHYSICAL = ROOT/'build/physical'
BASE_FIXED = '9b8add773d2361fab910a0960b8157c3d9edfcd8caa504056b29f0aa74f09e70'
def load(p):
    return json.loads(Path(p).read_bytes())
def save(p,v):
    path=Path(p)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(path)
def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
sys.path.insert(0,str(OLD))

sys.path.insert(0,str(ROOT))
