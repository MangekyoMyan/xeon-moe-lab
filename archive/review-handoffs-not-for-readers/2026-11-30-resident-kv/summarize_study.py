"""Validate the retained synthetic states and timings from raw receipts and native trace rows."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT=Path(__file__).resolve().parent
E=ROOT/"evidence"

def read(path):return json.loads(Path(path).read_bytes())
def sequence(path):return list(map(json.loads,Path(path).read_text().splitlines()))
def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def export_trace():
    dest=E/"rows";dest.mkdir(exist_ok=True)
    rows=[]
    for log in sorted((ROOT/"runs").glob("*/trace/calls.jsonl")):
        for call in sequence(log):
            if call["phase"] not in {"disk-control","ram-return","long-control","long-return"}:continue
            record={k:v for k,v in call.items() if k!="logits_file"}
            record["run"]=log.parent.parent.name
            if "logits_file" in call:
                p=log.parent/call["logits_file"];sha=digest(p);out=dest/(sha+".f32")
                if not out.exists():out.write_bytes(p.read_bytes())
                assert p.stat().st_size==129280*4 and digest(out)==sha
                record["row_sha256"]=sha
            rows.append(record)
    (E/"native-calls.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))

def compare_rows(a,b):
    def records(phase):
        return [v for v in sequence(E/"native-calls.jsonl") if v["phase"]==phase]
    lhs,rhs=records(a),records(b)
    assert lhs and len(lhs)==len(rhs)
    keys=("input_ids","pos","ubatches","outputs","row_sha256")
    assert all(all(x.get(k)==y.get(k) for k in keys) for x,y in zip(lhs,rhs))
    for x in lhs:
        if "row_sha256" in x:
            p=E/"rows"/(x["row_sha256"]+".f32")
            assert p.stat().st_size==129280*4 and digest(p)==x["row_sha256"]
    return sum(bool(x.get("row_sha256")) for x in lhs)

def summary():
    small,returned=[read(E/("retention-"+tag+".json")) for tag in ("control","return")]
    assert small["epoch"]!=returned["epoch"] and returned["disk_temporarily_absent"]
    assert returned["recovery"]["restore_tier"]=="host_ram" and returned["recovery"]["replayed"]==0
    assert small["ids"]==returned["ids"] and small["answer"]["content"]==returned["answer"]["content"]
    assert returned["answer"]["timings"]["cache_n"]==3501 and returned["answer"]["timings"]["prompt_n"]==17
    large,b=read(E/"large-control.json"),read(E/"large-return.json")
    ref,follow=large["follow"],b["follow"]
    assert ref["epoch"]!=follow["epoch"] and b["disk_temporarily_absent"]
    assert ref["ids"]==follow["ids"] and ref["answer"]["content"]==follow["answer"]["content"]
    assert b["recovery"]["from_position"]==32768 and b["recovery"]["replayed"]==0 and b["recovery"]["restore_tier"]=="host_ram"
    assert follow["answer"]["timings"]["cache_n"]==32768
    assert follow["answer"]["timings"]["prompt_n"]==len(ref["ids"])
    assert b["checkout"]["replayed"]==0 and b["checkout"]["exact_head"]
    stages=sequence(E/"filled-stages.jsonl")
    totals=[];last_goal={}
    for v in stages:
        c=v["geometry"]["context"];mem=v["mark"]["ram"];t=v["answer"]["timings"]
        assert t["cache_n"]==v["old"] and t["prompt_n"]==v["goal"]-v["old"]
        assert v["old"]==last_goal.get(c,0);last_goal[c]=v["goal"]
        assert mem["resident_pages"]==mem["total_pages"] and mem["bytes"]==v["mark"]["snapshot"]["image_bytes"]
        events=v["native_progress"];counts=Counter(z["kind"] for z in events)
        gaps=[(y["at_ns"]-x["at_ns"])/1e9 for x,y in zip(events,events[1:])]
        totals.append(dict(context=c,ubatch=v["geometry"]["ubatch"],text_only=v["geometry"]["text_only"],
            goal=v["goal"],reused=t["cache_n"],new=t["prompt_n"],wall_seconds=v["elapsed_ms"]/1000,
            prefill_tokens_per_second=t["prompt_n"]*1000/t["prompt_ms"],body=v["answer"]["content"],
            mark_seconds=v["mark_disk_and_ram_ms"]/1000,image_bytes=mem["bytes"],pages=mem["total_pages"],
            sha=mem["sha256"],progress=dict(counts),largest_interevent_seconds=max(gaps,default=None)))
    ram=read(E/"retained-after-return.json")
    main=next(m for m in ram["status"]["marks"] if m["name"]=="prefix-32768")
    assert main["position"]==32768 and main["sha256_verified"] and main["resident_pages"]==main["total_pages"]
    assert ram["status"]["swap_free"] and ram["earlier_3501"]["marks"][0]["sha256_verified"]
    samples=sequence(E/"allocation-samples.jsonl")
    probes=[]
    for a in sequence(E/"allocations.jsonl"):
        rows=[x for x in samples if x["run"]==a["run"]]
        p=dict(run=a["run"],geometry=a["geometry"],part=a["part"],success=a["success"],
               minimum_sampled_available_GiB=min((x["available_kib"]/1024**2 for x in rows),default=None),
               maximum_sampled_GPU_MiB=max((x["gpu"]["vram_used_MiB"] for x in rows),default=None))
        if a["success"]:
            p.update(ready_gpu=a["first"]["gpu_mib_and_watts"],end_gpu=a["final"]["gpu_mib_and_watts"],
                     rss_peak_bytes=a["final"]["proc_bytes"].get("VmHWM"),mlock_bytes=a["final"]["proc_bytes"].get("VmLck"))
        else:p.update(reason=a["native_allocation_errors"],guard=a["guard"])
        probes.append(p)
    r=read(E/"simulation-replay.json");cal=read(E/"raw-calibration.json")
    assert len([v for n,v in r.items() if n.endswith(".csv") and v["same_bytes"]])==6
    assert all(v["same_values"] for v in r.values()) and cal["measured_image_sizes_matched"]==29
    train=read(E/"after-cases.json");assert train["two_intervals"]["preview"]==train["two_intervals"]["saved"]==[4,8,12]
    return dict(synthetic=True,slots=probes,stages=totals,selected=ram["selected"],store=ram["store"],
        retained=main,small_restore=dict(position=3501,old_replayed=0,new=17,bytes=small["keep"]["ram"]["bytes"],
                                        full_vocab_rows_bit_equal=compare_rows("disk-control","ram-return")),
        large_restore=dict(position=32768,old_replayed=0,new=follow["answer"]["timings"]["prompt_n"],
                route_ms=b["recovery"].get("route_ms"),native=b["recovery"].get("native_restore_receipt"),
                next_text=follow["answer"]["content"],same_body=True,full_vocab_rows_bit_equal=compare_rows("long-control","long-return")),
        original_review_extrapolation=cal,full_million_input_measured=False)

if __name__=="__main__":
    if "--export-trace" in sys.argv:export_trace()
    result=summary()
    if "--write" in sys.argv:(ROOT/"SUMMARY.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    else:
        assert read(ROOT/"SUMMARY.json")==result
        print("Native rows, actual replay counts, RAM residency, context/IO and simulation receipts agree.")
