"""Re-tokenize the original synthetic edit fixture and build one deterministic 1,024-ID extension."""
from copy import deepcopy
import gzip
import struct
from study_common import *
from native import common_tokens,unpack

PREVIOUS=R.parent/"restore-prefill-20261201"
BASE=98304
LENGTH=1024
MARK="prefix-98304"
BASE_SHA="d179388f7839d9b2eda1c878f7ec60a4d018bced9bd93b27e91c3beace7b487f"
def h(data):return hashlib.sha256(data).hexdigest()
def stamp():return dict(mono_ns=time.monotonic_ns(),unix_ns=time.time_ns())
def gzip_bytes(p,raw):
    if p.exists():
        with gzip.open(p,"rb") as f:assert f.read()==raw
        return
    with p.open("xb") as out, gzip.GzipFile(filename="",mode="wb",mtime=0,fileobj=out) as gz:gz.write(raw)

def recover_edit_ids(n):
    oldroot=PREVIOUS/"paired-catalog"
    s=point(oldroot,"s65536");base=s["tokens"];original=json.loads(s["messages"])
    assert len(base)==4*65536 and s["compat"]==n.compat
    old={k:read(PREVIOUS/"evidence"/(k+".json")) for k in ("old-tail","edit-after","edit-at")}
    def msg(assistant,end):
        history=deepcopy(original);assert history[-1]["role"]=="assistant"
        history[-1]["content"]=assistant
        return [*history,dict(role="user",content=end+" 。英語の OK とだけ答えてください。")]
    recovered={}
    for repeat in (48,36,56,32):
        shared=" 試験"+" x"*repeat
        pair={k:pack(n.render(msg(original[-1]["content"],shared+ending))) for k,ending in (("old-tail"," old"),("edit-after"," new"))}
        if all(h(v)==old[k]["input_sha"] for k,v in pair.items()):
            recovered.update(pair);break
    for answer in ("No","B","いいえ","確認","x"):
        edge=pack(n.render(msg(answer," 確認")))
        if h(edge)==old["edit-at"]["input_sha"]:
            recovered["edit-at"]=edge;break
    assert set(recovered)==set(old) and all(v.startswith(base) and len(v)//4==old[k]["result"]["processed"] for k,v in recovered.items())
    assert active(oldroot)["tokens"]==recovered["edit-at"]
    cases={}
    prev="old-tail"
    for k in ("edit-after","edit-at"):
        common=common_tokens(recovered[prev],recovered[k])
        old_rec=old[k]["result"]
        assert common==old_rec["common_prefix"] and old_rec["restored_prefix"]==s["id"]
        assert common-65536==old_rec["resume"]["old_replayed"] and len(recovered[k])//4-common==old_rec["resume"]["new_input"]
        cases[k]=dict(previous=prev,common=common,from_position=65536,old_replayed=common-65536,new_input=len(recovered[k])//4-common)
        prev=k
    gzip_bytes(E/"base-65536.i32le.gz",base)
    d=dict(fixture="same native template and tokenizer; reconstructed from synthetic messages; originals matched by full input SHA-256",
           base_position=65536,base_ids_sha256=h(base),image_sha256=s["sha"],compat=s["compat"],
           repeat=repeat,edge_assistant=answer,sequences={k:dict(ids_after_base=unpack(v[len(base):]),full_ids_sha256=h(v),
           processed=len(v)//4,original_receipt_sha256=digest(PREVIOUS/"evidence"/(k+".json"))) for k,v in recovered.items()},cases=cases)
    put(E/"edit-ids.json",d)
    return base

def make_input(n,p,count,pad):
    old=json.loads(p["messages"])
    lines=[f"区画{i:05d}・{'東西南北'[(i*13)%4]}倉庫・照合番号{(i*37+731)%997:03d}。" for i in range(count)]
    text="試験用の架空台帳です。\n"+"\n".join(lines)+"\n余白"+" x"*pad+"\n確認できたら OK とだけ答えてください。"
    return n.render([*old,dict(role="user",content=text)])

def prepare(arm,binding):
    n=Native(binding);p=point(LIVE,MARK);base=p["tokens"]
    a=active(LIVE)
    assert n.compat==p["compat"] and n.geometry==G.describe() and p["sha"]==BASE_SHA and p["bytes"]==327846992
    assert a["name"]=="continue-dec01" and a["head"]==p["id"] and a["tokens"]==base and len(base)==4*BASE
    if arm=="control":
        old=recover_edit_ids(n);assert base.startswith(old)
        gzip_bytes(E/"base-65536-to-98304.i32le.gz",base[len(old):])
        lo,hi=0,128
        assert len(make_input(n,p,hi,0))>BASE+LENGTH
        while lo<hi:
            mid=(lo+hi+1)//2
            if len(make_input(n,p,mid,0))<=BASE+LENGTH:lo=mid
            else:hi=mid-1
        count=max(0,lo-1);pad=BASE+LENGTH-len(make_input(n,p,count,0));assert pad>=0
        for _ in range(6):
            ids=make_input(n,p,count,pad)
            if len(ids)==BASE+LENGTH:break
            pad+=BASE+LENGTH-len(ids)
    else:
        first=read(E/"input-control.json");count=first["records"];pad=first["padding"]
        ids=make_input(n,p,count,pad)
    raw=pack(ids);assert len(ids)==BASE+LENGTH and raw.startswith(base)
    row=dict(prefix=BASE,suffix=ids[BASE:],full_sha256=h(raw),prefix_ids_sha256=h(base),records=count,padding=pad,
        total=len(ids),compat=n.compat,source_image=BASE_SHA,source_bytes=p["bytes"],source_sid=p["id"])
    if arm!="control":assert row==first
    put(E/("input-"+arm+".json"),row)

def send(arm,run,binding):
    import fcntl
    n=Native(binding);root=LIVE
    with contextlib.ExitStack() as stack:
        for lock in (n.socket.with_suffix(".writer.lock"),root/"manager.lock",P/"user-store/manager.lock"):
            handle=stack.enter_context(lock.open("a+b"));fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        p=point(root,MARK);st=active(root)
        assert n.compat==p["compat"] and st["head"]==p["id"] and st["tokens"]==p["tokens"] and p["sha"]==BASE_SHA
        inp=read(E/("input-"+arm+".json"))
        raw=p["tokens"]+pack(inp["suffix"]);assert h(raw)==inp["full_sha256"] and len(raw)==4*(BASE+LENGTH)
        events=[]
        def progress(v):
            events.append(dict(**stamp(),**v))
            if v.get("kind")=="prompt_progress" and (v["cache"]!=BASE or v["total"]!=BASE+LENGTH):
                raise RuntimeError("unexpected cache boundary; cancel without replay")
        n.on_progress=progress
        ids=unpack(raw);deltas=[]
        with (E/("dispatched-"+arm+".json")).open("x") as out:
            json.dump(dict(at=stamp(),epoch=n.epoch,sha=inp["full_sha256"]),out)
        start=stamp();ans=n.generate(ids,1,lambda s:deltas.append(dict(at=stamp(),text=s)));end=stamp()
        t=ans["timings"]
        put(E/("request-"+arm+".json"),dict(arm=arm,start=start,end=end,epoch=n.epoch,answer=ans,progress=events,deltas=deltas,full_sha256=h(raw)))
        assert any(v.get("kind")=="prompt_progress" for v in events)
        assert t["cache_n"]==BASE and t["prompt_n"]==LENGTH and t["predicted_n"]==len(ans["sampled"])==1
        assert active(root)["head"]==p["id"] and active(root)["tokens"]==p["tokens"]

if __name__=="__main__":
    op,arm,run,b=sys.argv[1:]
    if op=="prepare":prepare(arm,Path(b))
    elif op=="send":send(arm,Path(run),Path(b))
    else:raise ValueError(op)
