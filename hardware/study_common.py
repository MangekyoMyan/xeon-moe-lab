"""Guarded single-slot experiments on synthetic catalogs and the retained public test ledger."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
import time

R=Path(__file__).resolve().parent
P=R.parent/"checkpoint-long-context-20261130"
E=R/"evidence"
F=R/"checkout/current/experiments/state-branches"
sys.path.insert(0,str(F))
from branchctl import rpc
from native import Native, digest, image_tokens, pack
from resident import offline_status, resident_pages, workspace_status
from slot_geometry import SlotGeometry
from x9ram_pilot import engine, manager, private, window
G=SlotGeometry(1048576,128,True)
LIVE=G.store(P)
SOURCE="prefix-32768"
SOURCE_SHA="e5e7967102e53c700c8012e6883a985ca01d0074c4882f6723ab87bfc4a36763"
def read(p):return json.loads(Path(p).read_bytes())
def put(p,data):Path(p).write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")
def append(p,data):
    with Path(p).open("a") as out:out.write(json.dumps(data,ensure_ascii=False,separators=(",",":"))+"\n")
def ro(root):
    c=sqlite3.connect((root/"branches.sqlite3").resolve().as_uri()+"?mode=ro",uri=True)
    c.row_factory=sqlite3.Row
    return c
def point(root,name):
    with contextlib.closing(ro(root)) as db:
        return dict(db.execute("SELECT s.* FROM snapshots s JOIN marks m ON m.sid=s.id WHERE m.name=?",(name,)).fetchone())
def active(root):
    with contextlib.closing(ro(root)) as db:
        return dict(db.execute("SELECT b.* FROM branches b JOIN control ON b.id=control.active").fetchone())
def usage(root):
    with contextlib.closing(ro(root)) as db:
        budget=db.execute("SELECT budget FROM control").fetchone()[0]
        disk=list(db.execute("SELECT sha,bytes FROM blobs WHERE resident=1 ORDER BY sha"))
        pins=list(db.execute("""SELECT DISTINCT b.sha,b.bytes FROM blobs b JOIN snapshots s ON b.sha=s.sha
                         WHERE b.resident=1 AND s.id IN (SELECT sid FROM marks WHERE pin=1 UNION
                         SELECT coalesce(head,base) FROM branches WHERE pin=1) ORDER BY b.sha"""))
        return dict(budget=budget,resident_bytes=sum(r["bytes"] for r in disk),
                    pinned_bytes=sum(r["bytes"] for r in pins),blobs=[dict(r) for r in disk],
                    pinned=[dict(r) for r in pins])
def cmd(root,op,**kw):
    return rpc(root,dict(op=op,ticket=rpc(root,{"op":"ticket"})["ticket"],**kw))
def prepared_request(root,op,**kw):return dict(op=op,ticket=rpc(root,{"op":"ticket"})["ticket"],**kw)
def follow_messages(messages):
    return [*messages,dict(role="user",content="台帳を受け取りましたか。英語の OK とだけ答えてください。")]
def phase(run,name):(run/"trace/phase").write_text(name+"\n")
def unpriv(script,*args):
    owner=R.stat()
    subprocess.run([sys.executable,"-B",str(script),*map(str,args)],user=owner.st_uid,group=owner.st_gid,
                   extra_groups=[],check=True)
def meminfo():
    selected={"MemAvailable","Shmem","Cached","SwapTotal"}
    return {r.split(":",1)[0]:int(r.split()[1])*1024 for r in Path("/proc/meminfo").read_text().splitlines() if r.split(":",1)[0] in selected}
def io(pid):
    try:return {line.split(":")[0]:int(line.split()[1]) for line in Path(f"/proc/{pid}/io").read_text().splitlines()
                if line.split(":")[0] in ("read_bytes","rchar")}
    except (FileNotFoundError,PermissionError):return None
def idelta(a,b):return {k:b[k]-a[k] for k in a} if a and b else None
@contextlib.contextmanager
def sampling(run):
    done=threading.Event();errors=[]
    def sample():
        last=0
        while True:
            try:
                f=run/"health.json"
                if f.exists():
                    data=read(f)
                    for x in data.get("recent_samples",[]):
                        if x["unix"]>last:
                            append(E/"host-samples.jsonl",dict(run=run.name,unix=x["unix"],available_kib=x["available_kib"],
                                   gpu=x["gpu"],cpu_C=x["cpu_C"]))
                            last=x["unix"]
            except (json.JSONDecodeError,FileNotFoundError):pass
            except Exception as e:errors.append(repr(e));return
            if done.wait(4):return
    t=threading.Thread(target=sample,daemon=True);t.start()
    try:yield
    finally:
        done.set();t.join(8)
        if errors:raise RuntimeError(errors)
def assert_pins_preserved(before,after):
    def pins(v):
        return {(Path(c["catalog"]).name,m["name"]):(m["sha"],m["position"],m["bytes"]) for c in v["catalogs"] for m in c["marks"]}
    b,a=pins(before),pins(after)
    assert b.items()<=a.items()
    for c in after["catalogs"]:
        for m in c["marks"]:
            assert m["ram_image_verified"] and m["disk_backup_verified"] and m["resident_pages"]==m["total_pages"]
