"""Atomically point the existing x9ram CLI at the tested compatible source. Keep its data workspace."""
from pathlib import Path
import hashlib,json,os,subprocess,tempfile
R=Path(__file__).resolve().parent
def main():
    p=R.parent/"checkpoint-long-context-20261130"/"branch"
    src=R/"checkout/current/experiments/state-branches/x9ram-branch"
    expected=json.loads((R/"evidence/baseline-identity.json").read_bytes())
    original=p.read_bytes()
    old=R.parent/"resident-restore-20261130/checkout/current/experiments/state-branches/x9ram-branch"
    assert hashlib.sha256(original).hexdigest()==expected["entry_sha256"] and original.count(os.fsencode(old))==1
    assert b'export XEON_BRANCH_WORKSPACE="$here"' in original and old.is_file() and src.is_file()
    assert p.stat().st_uid==os.getuid() and os.access(src,os.X_OK)
    new=original.replace(os.fsencode(old),os.fsencode(src))
    temp=None
    try:
        with tempfile.NamedTemporaryFile(dir=p.parent,prefix=".new-entry-dec01-",delete=False) as f:
            temp=Path(f.name);f.write(new);f.flush();os.fchmod(f.fileno(),p.stat().st_mode&0o777);os.fsync(f.fileno())
        assert p.read_bytes()==original
        assert "--keep-existing-images" in subprocess.check_output([str(temp),"mark","--help"],text=True)
        os.replace(temp,p)
        fd=os.open(p.parent,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)
    finally:
        if temp:temp.unlink(missing_ok=True)
    assert "--keep-existing-images" in subprocess.check_output([str(p),"mark","--help"],text=True)
    assert "--context-tokens" in subprocess.check_output([str(p),"open","--help"],text=True)
    result=dict(entry=str(p),workspace=str(p.parent),before_sha256=hashlib.sha256(original).hexdigest(),after_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                original_wrapper=original.decode(),installed_source=str(src),mark_option_verified=True)
    (R/"evidence/installed.json").write_text(json.dumps(result,indent=2)+"\n")
if __name__=="__main__":main()
