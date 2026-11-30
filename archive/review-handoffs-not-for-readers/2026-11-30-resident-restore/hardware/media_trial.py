"""Compare native RAM vs a separate warm/cold disk inode for exactly the same immutable state."""
from pathlib import Path
import contextlib
import os
import shutil
import sys
import time
from types import SimpleNamespace
from study_common import *
from storage import Store

ORDERS=(("ram","disk","cold"),("disk","cold","ram"),("cold","ram","disk"),("cold","disk","ram"),("ram","cold","disk"))
def seed(root,first):
    assert root.parent==R and root.name in ("sample-a","sample-b") and not root.exists()
    root.mkdir(mode=0o700);images=root/"images";images.mkdir(mode=0o700)
    p=point(LIVE,SOURCE);assert p["sha"]==SOURCE_SHA and len(p["tokens"])==32768*4
    disk=images/(p["sha"]+".slot");real=LIVE/"images"/disk.name
    with real.open("rb") as src,disk.open("xb") as dest:
        shutil.copyfileobj(src,dest,1024**2);dest.flush();os.fsync(dest.fileno())
    assert not os.path.samestat(real.stat(),disk.stat())
    assert digest(disk)==p["sha"] and image_tokens(disk,G.context)==p["tokens"]
    disk.chmod(0o400)
    n=SimpleNamespace(images=images,compat=p["compat"],epoch="unbound",limit=G.context)
    s=Store(root,n,512*1024**2)
    try:
        with s.tx():
            # A disposable root snapshot; identical native bytes, actual ID sequence, messages and pending ID.
            s.db.execute("INSERT INTO snapshots VALUES(?,?,?,?,?,?,?,?,?)",(p["id"],None,p["compat"],p["tokens"],p["pending"],p["messages"],p["sha"],p["bytes"],p["created"]))
            s.db.execute("INSERT INTO blobs VALUES(?,?,1,0)",(p["sha"],p["bytes"]))
            s.db.execute("INSERT INTO marks VALUES('bench-seed',?,1)",(p["id"],))
            s.db.execute("UPDATE branches SET base=?,head=?,tokens=?,pending=?,messages=?",(p["id"],p["id"],p["tokens"],p["pending"],p["messages"]))
        if first=="ram":
            s.ram.ensure(p,n.limit)
            with s.tx():s.db.execute("INSERT INTO ram_marks VALUES(?,?,?)",("bench-seed",p["id"],p["sha"]))
    finally:s.db.close()
    return dict(catalog=str(root),inode=disk.stat().st_ino,device=disk.stat().st_dev,real_inode=real.stat().st_ino,
                bytes=p["bytes"],sha=p["sha"],seeded_tier=first)
def prime(path,tier):
    if tier=="disk":
        with path.open("rb") as f:
            while f.read(1024*1024):pass
    elif tier=="cold":
        # Only the experiment's separate inode is eligible for per-file eviction.
        assert path.resolve().parent.parent.name in {"sample-a","sample-b"}
        assert path.stat().st_nlink==1 and not os.path.samestat(path.stat(),(LIVE/"images"/path.name).stat())
        with path.open("rb") as f:
            os.fsync(f.fileno());os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
    return resident_pages(path)
def sample(root,run,binding,manager_pid,period):
    n=Native(binding);p=point(root,"bench-seed");msgs=follow_messages(json.loads(p["messages"]))
    ids=n.render(msgs);assert pack(ids).startswith(p["tokens"]) and len(ids)==32790
    expected=read(P/"evidence/large-return.json")["follow"]["ids"]
    assert ids[32768:]==expected
    disk=root/"images"/(SOURCE_SHA+".slot")
    original=LIVE/"images"/disk.name
    assert digest(disk)==SOURCE_SHA and not os.path.samestat(disk.stat(),original.stat())
    target_factor=read(run/"READY.json");pid=target_factor["pid"]
    def trial(tag,tier,numeric=False):
        current=rpc(root,{"op":"ram-status"})["marks"]
        if tier=="ram" and not current:cmd(root,"ram-keep",name="bench-seed")
        if tier!="ram" and current:
            rm=cmd(root,"ram-release",name="bench-seed")
            assert rm["disk_backup_verified"] and rm["remaining_ram_references"]==0
        registered=rpc(root,{"op":"ram-status"})["marks"]
        assert bool(registered)==(tier=="ram")
        # The native process and manager stay alive throughout the rotated block.
        cmd(root,"fork",name=tag,**{"from":"bench-seed"})
        out=cmd(root,"checkout",name=tag)
        assert out["exact_head"] and out["replayed"]==0 and out["from_snapshot"]==p["id"]
        path=(n.images/(".ram-"+disk.name)).resolve() if tier=="ram" else disk
        before=prime(path,tier)
        assert tier=="cold" or before["resident_pages"]==before["total_pages"]
        ticket=prepared_request(root,"recover");mi=io(manager_pid);ni=io(pid)
        t0=time.monotonic_ns();rec=rpc(root,ticket);t1=time.monotonic_ns()
        manager_io=idelta(mi,io(manager_pid));native_io=idelta(ni,io(pid))
        after=resident_pages(path)
        want_tier="host_ram" if tier=="ram" else "disk"
        expected_filename=(".ram-" if tier=="ram" else "")+disk.name
        assert rec["restore_tier"]==want_tier and rec["from_position"]==32768 and rec["replayed"]==0
        native=rec["native_restore_receipt"]
        assert native["filename"]==expected_filename and native["n_read"]==p["bytes"] and native["n_restored"]==32768
        check=(n.images/native["filename"]).stat();assert os.path.samestat(check,path.stat())
        req=prepared_request(root,"turn",messages=msgs,max_tokens=4);emitted=[]
        if numeric:phase(run,tag)
        try:
            q0=time.monotonic_ns()
            answer=rpc(root,req,emit=lambda t:emitted.append((time.monotonic_ns(),t)))
            q1=time.monotonic_ns()
        finally:
            if numeric:phase(run,"idle")
        assert answer["timings"]["cache_n"]==32768 and answer["timings"]["prompt_n"]==22 and emitted
        row=dict(tag=tag,period=period,run=run.name,manager_pid=manager_pid,native_pid=pid,epoch=n.epoch,
            numerical=numeric,requested=tier,effective=(tier if tier!="cold" or before["resident_pages"]==0 else "partial-cold"),
            sha=SOURCE_SHA,suffix_ids=expected,source=dict(path=str(path),filename=native["filename"],device=check.st_dev,inode=check.st_ino),
            residency_before=before,residency_after=after,restore=rec,recover_rpc_ms=(t1-t0)/1e6,manager_io=manager_io,native_io=native_io,
            ttft_ms=(emitted[0][0]-q0)/1e6,turn_ms=(q1-q0)/1e6,turn=answer)
        append(E/"media.jsonl",row)
    for block in (range(3) if period==0 else range(3,5)):
        for tier in ORDERS[block]:trial("b"+str(block)+"-"+tier,tier)
    if period==1:
        for tier in ("ram","disk","cold"):trial("compare-"+tier,tier,True)
    if rpc(root,{"op":"ram-status"})["marks"]:
        result=cmd(root,"ram-release",name="bench-seed");assert result["disk_backup_verified"]
def hardware():
    starts=[]
    for i,k in enumerate(("ram","disk")):
        unpriv(__file__,"seed",str(i))
    before=workspace_status(P/"user-store",True);put(E/"pins-before.json",before)
    assert all(m["disk_backup_verified"] and m["ram_image_verified"] for c in before["catalogs"] for m in c["marks"])
    with window(R,"MEDIA-32K"):
        for i,tier in enumerate(("ram","disk")):
            root=R/("sample-a" if i==0 else "sample-b")
            run=R/"runs"/f"m{i}-{int(time.time())}"
            with sampling(run),engine(R,root,run,observed=True,geometry=G) as binding:
                private(run/"trace/phase",False)
                unpriv(__file__,"first",str(i))
                with manager(root,binding,run/"manager.log",checkpoint_mode="off") as m:
                    v=read(run/"manager.startup.json");r=v["first_recovery"]
                    assert r["replayed"]==0 and r["from_position"]==32768 and r["restore_tier"]==("host_ram" if i==0 else "disk")
                    y=read(run/"READY.json")
                    starts.append(dict(period=i,tier=tier,run=run.name,ready=y,manager=v,
                        initial_residency=read(E/f"first-{i}.json"),open_to_manager_ready_ms=(v["manager_ready_ns"]-y["open_start_ns"])/1e6))
                    put(E/"first-opens.json",starts)
                    unpriv(__file__,"measure",str(i),str(run),str(binding),str(m.pid))
    after=workspace_status(P/"user-store",True);assert_pins_preserved(before,after);put(E/"pins-after-media.json",after)
if __name__=="__main__":
    if len(sys.argv)==1:hardware()
    else:
        part=sys.argv[1];i=int(sys.argv[2]);root=R/("sample-a" if i==0 else "sample-b")
        if part=="seed":put(E/f"seed-{i}.json",seed(root,("ram","disk")[i]))
        elif part=="first":
            path=root/"images"/((".ram-" if i==0 else "")+SOURCE_SHA+".slot")
            put(E/f"first-{i}.json",prime(path.resolve(),("ram","disk")[i]))
        elif part=="measure":sample(root,Path(sys.argv[3]),Path(sys.argv[4]),int(sys.argv[5]),i)
        else:raise ValueError(part)
