"""Guarded context allocation and real, incremental prefix retention. No live user chats are used."""
import contextlib
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import threading
import time
from ram_trial import R,F,cmd,engine,load,manager,offline_status,pack,private,put,rpc,snapshot,trace,window
from native import Native
from slot_geometry import SlotGeometry

E=R/"evidence"
def label(g):return f"c{g.context}-u{g.ubatch}"+("-text" if g.text_only else "")
def log(path,data):
    with path.open("a") as out:out.write(json.dumps(data,ensure_ascii=False,separators=(",",":"))+"\n")
def active(root):
    db=sqlite3.connect("file:"+str(root/"branches.sqlite3")+"?mode=ro",uri=True)
    try:
        r=db.execute("SELECT name,tokens,messages FROM branches WHERE id=(SELECT active FROM control)").fetchone()
        return r[0],r[1],json.loads(r[2])
    finally:db.close()
def target_messages(n,old,tokens,goal):
    def messages(k,pad):
        rows=[f"区画{i:05d}・{'東西南北'[(i*13)%4]}倉庫・照合番号{(i*37+731)%997:03d}。" for i in range(k)]
        return old+[dict(role="user",content="試験用の架空台帳です。\n"+"\n".join(rows)+"\n余白"+" x"*pad+"\n確認できたら OK とだけ答えてください。")]
    low,high=0,max(16,(goal-len(tokens)//4)//8+8)
    while len(n.render(messages(high,0)))<goal:high*=2
    while low<high:
        mid=(low+high+1)//2
        if len(n.render(messages(mid,0)))<=goal:low=mid
        else:high=mid-1
    count=max(0,low-1);pad=goal-len(n.render(messages(count,0)))
    assert pad>=0
    for _ in range(6):
        msgs=messages(count,pad);ids=n.render(msgs)
        if len(ids)==goal:break
        pad+=goal-len(ids)
    assert len(ids)==goal and pack(ids).startswith(tokens),"refuse to rebuild the committed input"
    return msgs,ids
def stage(n,root,g,goal):
    name,tokens,old=active(root);msgs,ids=target_messages(n,old,tokens,goal)
    progress=[]
    def report(v):progress.append(dict(at_ns=time.monotonic_ns(),**v))
    before=time.monotonic_ns()
    v=rpc(root,dict(op="turn",messages=msgs,max_tokens=1,ticket=rpc(root,{"op":"ticket"})["ticket"]),progress=report)
    elapsed=(time.monotonic_ns()-before)/1e6
    assert v["turn_committed"] and v["processed"]==goal and v["timings"]["cache_n"]==len(tokens)//4
    assert v["timings"]["prompt_n"]==goal-len(tokens)//4
    t=time.monotonic_ns()
    held=cmd(root,"mark",name="prefix-"+str(goal),pin=True,resident=True)
    mark_ms=(time.monotonic_ns()-t)/1e6
    ram=held["ram"]
    assert ram["resident_pages"]==ram["total_pages"] and ram["sha256"]==held["snapshot"]["image_sha256"]
    log(E/"filled-stages.jsonl",dict(geometry=g.describe(),store=str(root),branch=name,epoch=n.epoch,goal=goal,
        old=len(tokens)//4,elapsed_ms=elapsed,mark_disk_and_ram_ms=mark_ms,mark=held,answer=v,
        native_progress=progress,ids_sha256=__import__("hashlib").sha256(pack(ids)).hexdigest()))
    return held
def prompt_for_proof(n,root):
    _,tokens,msgs=active(root)
    msgs=msgs+[dict(role="user",content="台帳を受け取りましたか。英語の OK とだけ答えてください。")]
    ids=n.render(msgs);assert pack(ids).startswith(tokens)
    return msgs,ids
def proof_turn(n,root,run,phase,msgs,ids,n_cached):
    trace(run,phase)
    started=time.monotonic_ns()
    try:v=cmd(root,"turn",messages=msgs,max_tokens=4)
    finally:trace(run,"idle")
    assert v["timings"]["cache_n"]==n_cached and v["timings"]["prompt_n"]==len(ids)-n_cached
    return dict(phase=phase,epoch=n.epoch,run=run.name,elapsed_ms=(time.monotonic_ns()-started)/1e6,answer=v,ids=ids[-(len(ids)-n_cached):])
def worker(part,run,binding,g):
    n=Native(binding);root=g.store(R)
    assert n.limit==g.context and n.geometry==g.describe()
    if part in ("probe","fill"):
        # Preserve each reached state. A resumed trial uses its own existing marked prefix.
        _,tokens,_=active(root)
        for target in ([257,8192,32768] if part=="fill" else [257]):
            if len(tokens)//4>=target:continue
            stage(n,root,g,target)
            _,tokens,_=active(root)
        if part=="fill":
            assert len(tokens)//4==32768
            for branch in ("ram-verification","continue-32768"):
                cmd(root,"fork",name=branch,**{"from":"prefix-32768"})
            msgs,ids=prompt_for_proof(n,root)
            out=proof_turn(n,root,run,"long-control",msgs,ids,32768)
            moved=cmd(root,"checkout",name="ram-verification")
            assert moved["restore_tier"]=="host_ram" and moved["replayed"]==0
            put(E/"large-control.json",dict(geometry=g.describe(),follow=out,checkout=moved))
    else:
        p=cmd(root,"recover")
        assert p["restore_tier"]=="host_ram" and p["from_position"]==32768 and p["replayed"]==0
        point=cmd(root,"inspect",kind="snapshot",name="prefix-32768")
        sha=point["image_sha256"]
        assert not (root/"images"/(sha+".slot")).exists()
        msgs,ids=prompt_for_proof(n,root)
        out=proof_turn(n,root,run,"long-return",msgs,ids,32768)
        moved=cmd(root,"checkout",name="continue-32768")
        assert moved["restore_tier"]=="host_ram" and moved["replayed"]==0
        put(E/"large-return.json",dict(geometry=g.describe(),recovery=p,follow=out,checkout=moved,
                ram=rpc(root,dict(op="ram-status",verify=True)),disk_temporarily_absent=True))
@contextlib.contextmanager
def sample(run,g):
    done=threading.Event();errors=[]
    def gather():
        last=0
        while not done.is_set():
            try:
                path=run/"health.json"
                if path.exists():
                    h=load(path)
                    for point in h.get("recent_samples",[]):
                        if point["unix"]>last:
                            log(E/"allocation-samples.jsonl",dict(run=run.name,geometry=g.describe(),timestamp=point["unix"],
                                    available_kib=point["available_kib"],gpu=point["gpu"],cpu_C=point["cpu_C"]))
                            last=point["unix"]
            except (FileNotFoundError,json.JSONDecodeError):pass
            except Exception as exc:errors.append(repr(exc));return
            done.wait(4)
    t=threading.Thread(target=gather,daemon=True);t.start()
    try:yield
    finally:
        done.set();t.join(8)
        if errors:raise RuntimeError(errors)
def one(g,part,index):
    run=R/"runs"/f"c{index}-{int(time.time())}";root=g.store(R)
    assert len(os.fsencode(run/"native.sock"))<107
    checked=None;owner=R.stat()
    try:
        with sample(run,g),engine(R,root,run,observed=part!="probe",geometry=g) as b:
            if part!="probe":private(run/"trace/phase",False)
            first=snapshot(run,"ready")
            with manager(root,b,run/"manager.log",checkpoint_mode="off"):
                subprocess.run([sys.executable,"-B",__file__,"worker",part,str(run),str(b),str(g.context),str(g.ubatch),str(int(g.text_only))],
                     check=True,user=owner.st_uid,group=owner.st_gid,extra_groups=[])
            final=snapshot(run,"after-request")
            checked=dict(run=run.name,part=part,geometry=g.describe(),success=True,first=first,final=final,identity=load(run/"READY.json")["identity"])
    except Exception as exc:
        h=load(run/"health.json") if (run/"health.json").exists() else {}
        last=(run/"server.stderr.log").read_text(errors="replace").splitlines() if (run/"server.stderr.log").exists() else []
        native=[line[:500] for line in last if re.search(r'out of memory|failed to allocate|alloc_buffer.*fail|insufficient.*memory|alloc.*failed',line,re.I)]
        checked=dict(run=run.name,part=part,geometry=g.describe(),success=False,error=repr(exc),native_allocation_errors=native[-8:],
                     status=h.get("status"),guard=h.get("error"),child_returncode=h.get("child_returncode"))
        log(E/"allocations.jsonl",checked)
        if native and not h.get("error") and not (run/"STOP_REQUESTED").exists():return False
        raise
    log(E/"allocations.jsonl",checked)
    return True
def hardware():
    # Lower ubatch reduces workspace for a text-only use case. Try a smaller geometry
    # only on an observed native allocation failure, never resume after a hardware guard trip.
    options=[(256,False),(256,True),(128,True)]
    index=0;last=None;located=None
    with window(R,"LARGE-RAM"):
        for c in (262144,524288,1048576):
            succeeds=False
            for u,text_only in options:
                g=SlotGeometry(c,u,text_only)
                index+=1
                if one(g,"fill" if c==1048576 else "probe",index):
                    succeeds=True;last=g
                    options=options[options.index((u,text_only)):]
                    break
            if not succeeds:break
            if c==1048576:located=g
        if located is None:
            if last is None:raise RuntimeError("no tested enlarged slot could be allocated")
            index+=1
            if not one(last,"fill",index):raise RuntimeError("last working geometry could not be reopened")
            located=last
        root=located.store(R)
        d=next(row for row in offline_status(root,True)["marks"] if row["name"]=="prefix-32768")
        disk=root/"images"/(d["sha"]+".slot");held=disk.with_name(".held-"+disk.name)
        assert disk.is_file() and not held.exists()
        os.rename(disk,held)
        try:
            if not one(located,"return",index+1):raise RuntimeError("second process could not allocate the selected geometry")
        finally:os.replace(held,disk)
    put(E/"retained-after-return.json",{"selected":located.describe(),"store":str(root),
        "status":offline_status(root,True),"earlier_3501":offline_status(R/'user-store',True)})
if __name__=="__main__":
    if len(sys.argv)>1:
        _,_,part,run,binding,c,u,t=sys.argv
        worker(part,Path(run),Path(binding),SlotGeometry(int(c),int(u),bool(int(t))))
    else:hardware()
