"""Two short divergent edits on the copy, with zero periodic saves and an explicit common-prefix timer."""
from copy import deepcopy
from scratch import *
from timed_window import clocks
from native import common_tokens

def main(run,binding):
    n=Native(binding);root=SCRATCH;size=65536
    source=point(root,"s65536");base_ids=source["tokens"]
    original=json.loads(source["messages"])
    assert active(root)["name"]=="b65536" and active(root)["head"]==source["id"]
    def msg(assistant,end):
        history=deepcopy(original)
        assert history[-1]["role"]=="assistant"
        history[-1]["content"]=assistant
        return [*history,dict(role="user",content=end+" 。英語の OK とだけ答えてください。")]
    for repeat in (48,36,56,32):
        shared=" 試験"+" x"*repeat
        old_msgs=msg(original[-1]["content"],shared+" old")
        mid_msgs=msg(original[-1]["content"],shared+" new")
        old_ids,mid_ids=(pack(n.render(m)) for m in (old_msgs,mid_msgs))
        if old_ids.startswith(base_ids) and mid_ids.startswith(base_ids) and size+32<=common_tokens(old_ids,mid_ids)<=size+128:
            break
    else:raise RuntimeError("could not construct the short post-checkpoint divergence")
    for answer in ("No","B","いいえ","確認","x"):
        edge_msgs=msg(answer," 確認")
        edge_ids=pack(n.render(edge_msgs))
        if edge_ids.startswith(base_ids) and common_tokens(mid_ids,edge_ids)==size:
            break
    else:raise RuntimeError("could not construct an exact divergence at the saved boundary")
    ids=[old_ids,mid_ids,edge_ids]
    assert all(raw.startswith(base_ids) for raw in ids)
    pm=common_tokens(ids[0],ids[1]);pe=common_tokens(ids[1],ids[2])
    assert size+32<=pm<=size+128 and pe==size
    assert len(ids[0])//4>pm and len(ids[1])//4>pe and len(ids[2])//4>pe
    def preplan(raw,p,strict=False):
        b=active(root)
        # The scratch catalog contains exactly two compatible full ancestors at 32K and 64K.
        # Verify registration and prefix at each candidate. For exact ends the engine must evaluate a final row.
        candidates=[point(root,"s"+str(k)) for k in SIZES]
        available=[q for q in candidates if raw.startswith(q["tokens"]) and len(q["tokens"])//4<=p
                   and not (strict and len(q["tokens"])//4==p)]
        chosen=max(available,key=lambda x:len(x["tokens"]),default=None)
        return dict(common=p,available=[len(q["tokens"])//4 for q in available],nearest_position=len(chosen["tokens"])//4 if chosen else 0,
                    head=b["head"],strict_end=strict)
    plans={}
    different_id=0 if base_ids[-4:]!=pack([0]) else 1
    just_before=base_ids[:-4]+pack([different_id])
    assert common_tokens(just_before,base_ids)==size-1
    for tag,raw,p,strict in (("edit-at",ids[2],pe,False),("edit-after",ids[1],pm,False),
                            ("just-before",just_before,size-1,False),("empty-suffix",base_ids,size,True)):
        plan=preplan(raw,p,strict);plan["prefix_replay_if_nearest"]=p-plan["nearest_position"]
        plan["execute"]=tag in ("edit-at","edit-after")
        plans[tag]=plan
    put(E/"edit-plans.json",plans)
    before=usage(root)
    for tag,m,raw,p in (("old-tail",old_msgs,ids[0],size),("edit-after",mid_msgs,ids[1],pm),("edit-at",edge_msgs,ids[2],pe)):
        old=active(root)
        assert common_tokens(old["tokens"],raw)==p
        if tag!="old-tail":assert len(old["tokens"])//4>p and p-plans[tag]["nearest_position"]<=256
        req=prepared_request(root,"turn",messages=m,max_tokens=1)
        def progress(v):
            if v.get("kind")=="prompt_progress" and v.get("cache")!=size:
                raise RuntimeError("unexpected cache boundary; do not run a long edit")
        t=clocks();events=[];a=rpc(root,req,lambda text:events.append(clocks()),progress=progress);end=clocks()
        assert a["timings"]["cache_n"]==size and a["processed"]==len(raw)//4
        assert a["checkpoint"]["attempt_positions"]==[] and a["common_prefix"]==p
        rec=a["resume"]
        if tag!="old-tail":
            assert a["restored_prefix"]==source["id"] and rec["restore_tier"]=="host_ram" and rec["from_position"]==size
        assert rec["old_replayed"]==p-size and rec["new_input"]==len(raw)//4-p
        put(E/(tag+".json"),dict(start=t,end=end,first=events[:1],new_ids=len(raw)//4-p,position=size,
                    previous_length=len(old["tokens"])//4,input_sha=hashlib.sha256(raw).hexdigest(),result=a,storage=usage(root)))
    after=usage(root)
    assert before==after
    put(E/"edit-storage.json",dict(before=before,after=after,mode="fixed",interval=1048576))

if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]))
