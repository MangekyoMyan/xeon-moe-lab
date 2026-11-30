"""Perform a single pass over each new ID and record the first restorable endpoint within the time budget."""
import fcntl
from timed_window import *

def messages_for(n,old,tokens,goal):
    # Same deterministic text fixture and actual tokenizer method as the published 32K trial.
    def make(k,pad):
        records=[f"区画{i:05d}・{'東西南北'[(i*13)%4]}倉庫・照合番号{(i*37+731)%997:03d}。" for i in range(k)]
        return [*old,dict(role="user",content="試験用の架空台帳です。\n"+"\n".join(records)+"\n余白"+" x"*pad+"\n確認できたら OK とだけ答えてください。")]
    lo,hi=0,(goal-len(tokens)//4)//8+8
    while len(n.render(make(hi,0)))<goal:hi*=2
    while lo<hi:
        mid=(lo+hi+1)//2
        if len(n.render(make(mid,0)))<=goal:lo=mid
        else:hi=mid-1
    count=max(0,lo-1);pad=goal-len(n.render(make(count,0)));assert pad>=0
    for _ in range(6):
        msgs=make(count,pad);ids=n.render(msgs)
        if len(ids)==goal:break
        pad+=goal-len(ids)
    assert len(ids)==goal and pack(ids).startswith(tokens)
    return msgs,ids,count
def proof(part,run,binding):
    # The normal manager has closed. Take its native writer lock and leave the
    # committed catalog head untouched while sampling the same diagnostic suffix.
    n=Native(binding);root=LIVE
    mark=read(E/"new-mark.json")["mark"];goal=mark["snapshot"]["processed"];named=mark["mark"]
    lock=n.socket.with_suffix(".writer.lock")
    with lock.open("a+b") as handle,(root/"manager.lock").open("a+b") as catalog_lock:
        for h in (handle,catalog_lock):fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
        a=active(root);p=point(root,named)
        assert a["name"]==BRANCH and a["head"]==p["id"] and a["tokens"]==p["tokens"] and len(p["tokens"])//4==goal
        msgs=follow_messages(json.loads(p["messages"]));ids=n.render(msgs)
        assert len(ids)>goal and pack(ids).startswith(p["tokens"])
        phase(run,part);times=[];t0=time.monotonic_ns()
        try:out=n.generate(ids,4,lambda _:times.append(time.monotonic_ns()))
        finally:phase(run,"idle")
        assert out["timings"]["cache_n"]==goal and out["timings"]["prompt_n"]==len(ids)-goal
        put(E/(part+".json"),dict(run=run.name,epoch=n.epoch,sha=p["sha"],sid=p["id"],suffix=ids[goal:],answer=out,
                                  first_text_ms=(times[0]-t0)/1e6 if times else None))

def size_at(n):
    return 29776+40984*min(n,256)+1308*n+3840*(n//2)

def budget(goal, evidence_name):
    prior=read(E/"initial-inventory.json")[str(LIVE)]["usage"]
    current=usage(LIVE)
    assert {(v["sha"],v["bytes"]) for v in current["blobs"]} == {(v["sha"],v["bytes"]) for v in prior["blobs"]}
    size=size_at(goal)
    disk=os.statvfs(LIVE);shm=os.statvfs("/dev/shm")
    m=meminfo()
    report=dict(goal=goal,predicted=size,prior=current,host=m,fs_free=disk.f_bavail*disk.f_frsize,shm_free=shm.f_bavail*shm.f_frsize,at=clocks())
    put(E/(evidence_name+".json"),report)
    assert current["resident_bytes"]+size<=current["budget"]
    assert report["fs_free"]>2*size and report["shm_free"]>size
    assert m["SwapTotal"]==0 and m["MemAvailable"]-2*size>=64*1024**3
    return current

def step(n, run, position, goal):
    b=active(LIVE)
    assert b["name"]==BRANCH and len(b["tokens"])==4*position
    msgs,ids,count=messages_for(n,json.loads(b["messages"]),b["tokens"],goal)
    assert len(ids)-position==32768 and pack(ids[:position])==b["tokens"]
    req=prepared_request(ENDPOINT,"turn",messages=msgs,max_tokens=1)
    first_progress=[]
    def progress(v):
        append(E/"progress.jsonl",dict(goal=goal,**clocks(),**v))
        if v.get("kind")=="prompt_progress" and not first_progress:
            first_progress.append(v)
            if v["cache"]!=position or v["total"]!=goal:
                raise RuntimeError("unexpected prompt reuse at first progress; abort this request")
    times=[]
    start=clocks()
    with (E/("sent-"+str(goal)+".json")).open("x") as f:
        json.dump(dict(goal=goal,origin=position,at=start,input_sha=hashlib.sha256(pack(ids)).hexdigest()),f)
    res=rpc(ENDPOINT,req,lambda _:times.append(clocks()),progress=progress)
    end=clocks()
    data=dict(goal=goal,origin=position,start=start,end=end,first_progress=first_progress,first=times[:1],
              run=run.name,records=count,input_sha=hashlib.sha256(pack(ids)).hexdigest(),result=res)
    put(E/("turn-"+str(goal)+".json"),data)
    after=active(LIVE)
    assert first_progress and res["turn_committed"] and res["processed"]==goal
    assert res["timings"]["cache_n"]==position and res["timings"]["prompt_n"]==goal-position
    assert after["tokens"]==pack(ids) and after["pending"]==pack(res["pending_sampled_ids"])
    return data

def grow(run,binding):
    n=Native(binding);source=point(LIVE,SOURCE_NAME)
    assert n.compat==source["compat"] and n.geometry==G.describe()
    assert active(LIVE)["head"]==source["id"] and source["sha"]==EXPECTED
    budget(98304,"before-growth")
    assert not (E/"growth-dispatched.json").exists()
    put(E/"growth-dispatched.json",dict(at=clocks(),remaining=seconds_left(),epoch=n.epoch))
    cmd(ENDPOINT,"fork",name=BRANCH,**{"from":SOURCE_NAME})
    movement=cmd(ENDPOINT,"checkout",name=BRANCH)
    assert movement["from_snapshot"]==source["id"] and movement["replayed"]==0 and movement["restore_tier"]=="host_ram"
    put(E/"checkout.json",movement)
    first=step(n,run,65536,98304)
    elapsed=(first["end"]["mono_ns"]-first["start"]["mono_ns"])/1e9
    left=seconds_left()
    # First observation is a lower bound for the second half only as a scheduling estimate.
    # Leave time to save, start a fresh model, validate and return the ordinary service.
    proceed = left > elapsed*1.15 + 460
    put(E/"midpoint-decision.json",dict(remaining_seconds=left,observed_first_seconds=elapsed,
        required_seconds_for_next=elapsed*1.15+460,continue_to_131072=proceed,at=clocks()))
    goal=98304
    if proceed:
        budget(131072,"before-second")
        step(n,run,98304,131072)
        goal=131072
    before=budget(goal,"before-save")
    start=clocks()
    rec=cmd(ENDPOINT,"mark",name="prefix-"+str(goal),pin=True,resident=True,keep_existing_images=True)
    end=clocks()
    post=usage(LIVE)
    put(E/"new-mark.json",dict(mark=rec,start=start,end=end,after=post,ram_status=meminfo()))
    assert rec["snapshot"]["processed"]==goal and rec["ram"]["bytes"]==size_at(goal)
    assert rec["ram"]["resident_pages"]==rec["ram"]["total_pages"]
    assert len(post["blobs"])==len(before["blobs"])+1 and post["resident_bytes"]-before["resident_bytes"]==size_at(goal)
    assert set(r["sha"] for r in before["blobs"])<=set(r["sha"] for r in post["blobs"])

if __name__=="__main__":
    action,run,binding=sys.argv[1:]
    if action=="grow":grow(Path(run),Path(binding))
    else:proof(action,Path(run),Path(binding))
