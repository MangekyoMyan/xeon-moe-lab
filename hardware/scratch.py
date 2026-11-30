"""A disposable two-point catalog with its own regular inodes and tmpfs namespace."""
import shutil
from types import SimpleNamespace
from study_common import *
from storage import Store,uid
from native import sync_dir

SCRATCH=R/"paired-catalog"
SIZES=(32768,65536)
def seed():
    assert not SCRATCH.exists()
    SCRATCH.mkdir(mode=0o700);images=SCRATCH/"images";images.mkdir(mode=0o700)
    points=[point(LIVE,"prefix-"+str(n)) for n in SIZES]
    assert points[1]["parent"]==points[0]["id"] and points[0]["compat"]==points[1]["compat"]
    n=SimpleNamespace(images=images,compat=points[0]["compat"],epoch="preparation",limit=G.context)
    s=Store(SCRATCH,n,2*1024**3);out={}
    try:
        for i,(length,p) in enumerate(zip(SIZES,points)):
            file=images/(p["sha"]+".slot");source=LIVE/"images"/file.name
            with source.open("rb") as a,file.open("xb") as b:
                shutil.copyfileobj(a,b,1024**2);b.flush();os.fsync(b.fileno())
            file.chmod(0o400);sync_dir(images)
            assert not os.path.samestat(file.stat(),source.stat()) and digest(file)==p["sha"]
            assert image_tokens(file,G.context)==p["tokens"] and len(p["tokens"])//4==length
            label="s"+str(length)
            with s.tx():
                s.db.execute("INSERT INTO snapshots VALUES(?,?,?,?,?,?,?,?,?)",
                    (p["id"],None if i==0 else points[0]["id"],p["compat"],p["tokens"],p["pending"],p["messages"],p["sha"],p["bytes"],p["created"]))
                s.db.execute("INSERT INTO blobs VALUES(?,?,1,0)",(p["sha"],p["bytes"]))
                s.db.execute("INSERT INTO marks VALUES(?,?,1)",(label,p["id"]))
                if not i:
                    s.db.execute("UPDATE branches SET name=?,base=?,head=?,tokens=?,pending=?,messages=?",
                        ("b"+str(length),p["id"],p["id"],p["tokens"],p["pending"],p["messages"]))
                else:
                    s.db.execute("INSERT INTO branches VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                        (uid(),"b"+str(length),p["id"],p["id"],p["id"],p["tokens"],p["pending"],p["messages"],0,0,time.time(),0))
            out[str(length)]=dict(sha=p["sha"],size=p["bytes"],file=str(file),inode=file.stat().st_ino,
                                  original_inode=source.stat().st_ino,device=file.stat().st_dev)
    finally:s.db.close()
    put(E/"copies.json",out)

def warm():
    p=point(SCRATCH,"s32768")
    n=SimpleNamespace(images=SCRATCH/"images",compat=p["compat"],epoch="preparation",limit=G.context)
    s=Store(SCRATCH,n,2*1024**3)
    try:
        data=[]
        for length in SIZES:
            label="s"+str(length);p=point(SCRATCH,label)
            info=s.ram.ensure(p,n.limit)
            with s.tx():
                s.db.execute("INSERT OR IGNORE INTO ram_marks VALUES(?,?,?)",(label,p["id"],p["sha"]))
                existing=s.db.execute("SELECT sid,sha FROM ram_marks WHERE name=?",(label,)).fetchone()
                assert (existing["sid"],existing["sha"])==(p["id"],p["sha"])
            path=s.ram.path(p["sha"])
            real=(LIVE/"images"/(".ram-"+p["sha"]+".slot")).resolve(strict=True)
            assert not os.path.samestat(real.stat(),path.stat())
            data.append(dict(**info,path=str(path),inode=path.stat().st_ino,device=path.stat().st_dev,original_inode=real.stat().st_ino))
    finally:s.db.close()
    receipt=E/"scratch-ram.json"
    if receipt.exists():
        assert all((r["inode"],r["sha256"])==(q["inode"],q["sha256"]) for r,q in zip(read(receipt),data))
    else:put(receipt,data)

if __name__=="__main__":
    {"seed":seed,"warm":warm}[sys.argv[1]]()
