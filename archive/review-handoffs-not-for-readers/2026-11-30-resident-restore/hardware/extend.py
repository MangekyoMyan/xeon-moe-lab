"""Extend the real retained 32K ledger once and pin exactly 65,536 evaluated IDs, then reopen it."""
import fcntl
from study_common import *

GOAL=65536
ENDPOINT=P/"user-store"
NAMED="prefix-65536"
BRANCH="continue-65536"
def predicted(p):
    raw=((128+G.ubatch+255)//256)*256
    return 29776+40984*min(raw,p)+1308*p+3840*(p//2)
def messages_for(n,old,tokens):
    # Same deterministic text fixture and actual tokenizer method as the published 32K trial.
    def make(k,pad):
        records=[f"区画{i:05d}・{'東西南北'[(i*13)%4]}倉庫・照合番号{(i*37+731)%997:03d}。" for i in range(k)]
        return [*old,dict(role="user",content="試験用の架空台帳です。\n"+"\n".join(records)+"\n余白"+" x"*pad+"\n確認できたら OK とだけ答えてください。")]
    lo,hi=0,(GOAL-len(tokens)//4)//8+8
    while len(n.render(make(hi,0)))<GOAL:hi*=2
    while lo<hi:
        mid=(lo+hi+1)//2
        if len(n.render(make(mid,0)))<=GOAL:lo=mid
        else:hi=mid-1
    count=max(0,lo-1);pad=GOAL-len(n.render(make(count,0)));assert pad>=0
    for _ in range(6):
        msgs=make(count,pad);ids=n.render(msgs)
        if len(ids)==GOAL:break
        pad+=GOAL-len(ids)
    assert len(ids)==GOAL and pack(ids).startswith(tokens) and len(tokens)//4==32768
    return msgs,ids,count
def grow(run,binding):
    n=Native(binding);source=point(LIVE,SOURCE)
    assert n.geometry==G.describe() and n.compat==source["compat"] and source["sha"]==SOURCE_SHA
    prior=usage(LIVE);ram=workspace_status(P/"user-store",False);mem=meminfo()
    st=os.statvfs(LIVE);shm=os.statvfs("/dev/shm")
    size=predicted(GOAL);assert size==222071888
    check=dict(expected_new_bytes=size,prior_disk=prior,prior_ram_bytes=ram['resident_file_bytes'],
               disk_free_bytes=st.f_bavail*st.f_frsize,tmpfs_free_bytes=shm.f_bavail*shm.f_frsize,
               host=mem,possible_retained_disk_bytes=prior["resident_bytes"]+size,reserve_bytes=64*1024**3)
    put(E/"growth-budget.json",check)
    assert prior["resident_bytes"]+size<=prior["budget"] and size<check["disk_free_bytes"] and size<check["tmpfs_free_bytes"]
    assert mem["MemAvailable"]-2*size>=check["reserve_bytes"],"insufficient headroom for the new image"
    status=rpc(ENDPOINT,{"op":"status"})
    assert all(m["name"]!=NAMED for m in status["marks"]),"the requested mark already exists; inspect before rerunning"
    names={b["name"]:b for b in status["branches"]}
    if BRANCH not in names:cmd(ENDPOINT,"fork",name=BRANCH,**{"from":SOURCE})
    else:assert names[BRANCH]["head"]==source["id"] and names[BRANCH]["processed"]==32768
    moved=cmd(ENDPOINT,"checkout",name=BRANCH)
    if moved.get("already_active"):moved=cmd(ENDPOINT,"recover")
    assert moved["replayed"]==0 and moved["from_snapshot"]==source["id"] and moved["restore_tier"]=="host_ram"
    branch=active(LIVE);assert branch["tokens"]==source["tokens"] and branch["head"]==source["id"]
    msgs,ids,count=messages_for(n,json.loads(branch["messages"]),branch["tokens"])
    request=prepared_request(ENDPOINT,"turn",messages=msgs,max_tokens=1)
    started=time.monotonic_ns();deltas=[]
    def report(event):
        append(E/"growth-progress.jsonl",dict(at_ns=time.monotonic_ns(),**event))
    answer=rpc(ENDPOINT,request,lambda t:deltas.append((time.monotonic_ns(),t)),progress=report)
    finished=time.monotonic_ns()
    assert answer["turn_committed"] and answer["processed"]==GOAL and answer["timings"]["cache_n"]==32768 and answer["timings"]["prompt_n"]==32768
    p=active(LIVE);assert p["name"]==BRANCH and p["tokens"]==pack(ids)
    put(E/"growth-turn.json",dict(run=run.name,epoch=n.epoch,geometry=n.geometry,start=started,end=finished,
        first_ns=(deltas[0][0] if deltas else None),initial_checkout=moved,answer=answer,synthetic_records=count,
        old_sha=SOURCE_SHA,normalized_ids_sha256=hashlib.sha256(pack(ids)).hexdigest()))
    mark_request=prepared_request(ENDPOINT,"mark",name=NAMED,pin=True,resident=True)
    mark_start=time.monotonic_ns();mark=rpc(ENDPOINT,mark_request,progress=lambda v:append(E/"mark-progress.jsonl",dict(at_ns=time.monotonic_ns(),**v)));mark_end=time.monotonic_ns()
    assert mark["snapshot"]["processed"]==GOAL and mark["ram"]["bytes"]==size
    assert mark["ram"]["sha256"]==mark["snapshot"]["image_sha256"] and mark["ram"]["resident_pages"]==mark["ram"]["total_pages"]
    post=usage(LIVE)
    assert {(r["sha"],r["bytes"]) for r in prior["blobs"]}<={(r["sha"],r["bytes"]) for r in post["blobs"]}
    assert post["resident_bytes"]==prior["resident_bytes"]+size
    put(E/"growth-mark.json",dict(mark=mark,start=mark_start,end=mark_end,post_usage=post,host=meminfo()))
def proof(part,run,binding):
    # The normal manager has closed. Take its native writer lock and leave the
    # committed catalog head untouched while sampling the same diagnostic suffix.
    n=Native(binding);root=LIVE
    lock=n.socket.with_suffix(".writer.lock")
    with lock.open("a+b") as handle,(root/"manager.lock").open("a+b") as catalog_lock:
        for h in (handle,catalog_lock):fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
        a=active(root);p=point(root,NAMED)
        assert a["name"]==BRANCH and a["head"]==p["id"] and a["tokens"]==p["tokens"] and len(p["tokens"])//4==GOAL
        msgs=follow_messages(json.loads(p["messages"]));ids=n.render(msgs)
        assert len(ids)>GOAL and pack(ids).startswith(p["tokens"])
        phase(run,part);times=[];t0=time.monotonic_ns()
        try:out=n.generate(ids,4,lambda _:times.append(time.monotonic_ns()))
        finally:phase(run,"idle")
        assert out["timings"]["cache_n"]==GOAL and out["timings"]["prompt_n"]==len(ids)-GOAL
        put(E/(part+".json"),dict(run=run.name,epoch=n.epoch,sha=p["sha"],sid=p["id"],suffix=ids[GOAL:],answer=out,
                                  first_text_ms=(times[0]-t0)/1e6 if times else None))
def hardware():
    before=workspace_status(P/"user-store",True);assert_pins_preserved(read(E/"pins-before.json"),before)
    # The second private process starts with an empty native slot.
    with window(R,"EXTEND-65536"):
        for i,part in enumerate(("growth-live","growth-return")):
            run=R/"runs"/f"g{i}-{int(time.time())}"
            with sampling(run),engine(R,LIVE,run,observed=True,geometry=G) as b:
                private(run/"trace/phase",False)
                with manager(LIVE,b,run/"manager.log",checkpoint_mode="off",endpoint=P/"user-store"):
                    startup=read(run/"manager.startup.json")
                    recovery=startup["first_recovery"];pos=32768 if i==0 else GOAL
                    assert recovery["replayed"]==0 and recovery["from_position"]==pos and recovery["restore_tier"]=="host_ram"
                    put(E/("open-"+part+".json"),dict(native=read(run/"READY.json"),manager=startup))
                    if i==0:unpriv(__file__,"grow",run,b)
                unpriv(__file__,part,run,b)
    final=workspace_status(P/"user-store",True);assert_pins_preserved(before,final)
    put(E/"pins-after-growth.json",final)
if __name__=="__main__":
    if len(sys.argv)==1:hardware()
    elif sys.argv[1]=="grow":grow(Path(sys.argv[2]),Path(sys.argv[3]))
    else:proof(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]))
