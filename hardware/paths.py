from pathlib import Path
import hashlib, json, subprocess, sys
ROOT=Path(__file__).resolve().parent
LAB=ROOT.parent
PREV=LAB/'pair-fixed-acceptance-20261202'
OLDER=LAB/'pair-integration-20261201'
SRC=LAB/'deepseek41-bringup-20261101/source'
BUILDBASE=LAB/'deepseek41-bringup-20261101/build'
BASE='ae43cf8a01f5c2e73383123db227847478604ea4'
LLAMA='ec408f2d981989869cf32b594b000838a1ca1528deff55ef99d5c08f16fd60d9'
SCHED='9b8add773d2361fab910a0960b8157c3d9edfcd8caa504056b29f0aa74f09e70'
E=ROOT/'evidence'
def read(p):return json.loads(Path(p).read_bytes())
def save(p,data):
    p=Path(p);tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def old_dirs():
    return [str(PREV/'build/physical'),*read(PREV/'BEFORE.json')['ld_library_path']]
