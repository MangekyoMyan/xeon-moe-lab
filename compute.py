"""Offline recomputation of interval rates, exact saved positions, paired clocks and FP32 row identities."""
from blocks import E,intervals,j,lines,stats
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
R=E.parent
SIZES=(32768,65536)
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def put(path,x):
    path.write_text(json.dumps(x,ensure_ascii=False,indent=2)+"\n")
def ms(x,k="mono_ns"):
    return (x["end"][k]-x["start"][k])/1e6
def rows_export():
    directory=E/"rows";directory.mkdir(exist_ok=True)
    out=[]
    prior=R.parent/"resident-restore-20261130"/"evidence"
    for d in lines(prior/"native-calls.jsonl"):
        if d["phase"] not in ("compare-ram","growth-live"):continue
        v={**d,"phase":"previous-"+d["phase"]}
        if "row_sha256" in v:
            data=prior/"rows"/(v["row_sha256"]+".f32");dest=directory/data.name
            if not dest.exists():dest.write_bytes(data.read_bytes())
            assert dest.stat().st_size==4*129280 and sha(dest)==v["row_sha256"]
        out.append(v)
    for p in sorted((R/"runs").glob("*/trace/calls.jsonl")):
        for a in lines(p):
            phase=a["phase"]
            if not phase.startswith(("proof-","qa-")):continue
            name=a.pop("logits_file",None)
            if name:
                path=p.parent/name;h=sha(path);dest=directory/(h+".f32")
                assert path.stat().st_size==4*129280
                if not dest.exists():dest.write_bytes(path.read_bytes())
                assert h==sha(dest)
                a["row_sha256"]=h
            out.append(dict(run=p.parent.parent.name,**a))
    (E/"row-index.jsonl").write_text("".join(json.dumps(v,separators=(",",":"))+"\n" for v in out))

def numeric(a,b):
    data=lines(E/"row-index.jsonl")
    first=[v for v in data if v["phase"]==a];second=[v for v in data if v["phase"]==b]
    assert len(first)==len(second)>0,(a,b,len(first),len(second))
    hashes=[];mismatches=[];differing_values=0;max_error=0.
    for index,(x,y) in enumerate(zip(first,second)):
        different=[k for k in ("pos","input_ids","outputs","ubatches") if x.get(k)!=y.get(k)]
        if different:mismatches.append(dict(call=index,fields=different))
        assert x["rc"]==y["rc"]==0 and ("row_sha256" in x)==("row_sha256" in y)
        if "row_sha256" in y:
            h=y["row_sha256"];p=E/"rows"/(h+".f32");assert p.stat().st_size==129280*4 and sha(p)==h
            other=E/"rows"/(x["row_sha256"]+".f32")
            assert sha(other)==x["row_sha256"] and other.stat().st_size==p.stat().st_size
            if h!=x["row_sha256"]:
                import struct
                left=other.read_bytes();right=p.read_bytes()
                differing_values+=sum(i!=j for i,j in zip(struct.iter_unpack("<I",left),struct.iter_unpack("<I",right)))
                max_error=max(max_error,max(abs(l[0]-r[0]) for l,r in zip(struct.iter_unpack("<f",left),struct.iter_unpack("<f",right))))
            hashes.append(h)
    assert len(hashes)>=2
    return dict(source=a,target=b,whole_FP32_rows=len(hashes),vocabulary=129280,hashes=hashes,
                differing_values=differing_values,max_abs_error=max_error,route_or_input_mismatches=mismatches,
                bit_exact=not mismatches and differing_values==0)

def diagnostic(d,op):
    v=d["result"]
    q=v["diag"] if op=="A" else v
    cpu=ms(q,"thread_ns");wall=ms(q,"wall_ns")
    time=v["route_phases_ms"]["sha_ms"] if op=="A" else v["phase_ms"]["sha_ms"] if op=="F" else wall
    return [time,cpu,wall,cpu/wall if wall else None]

def components(data,offline=False):
    result={}
    for length in SIZES:
        groups={};summaries={}
        for op in ("FRH" if offline else "AFRH"):
            records=[v for v in data if v["length"]==length and v.get("kind",v.get("op"))==op]
            if not records:continue
            values=[diagnostic(v,op) for v in records]
            summaries[op]={key:stats([x[i] for x in values]) for i,key in enumerate(("measured_ms","thread_cpu_ms","wall_ms","cpu_wall_ratio"))}
            for v,x in zip(records,values):
                groups.setdefault(v["group"],{})[op]=x[0]
        if summaries:
            result[str(length)]=dict(operations=summaries)
            if not offline:
                diffs=[g["F"]-g["A"] for g in groups.values() if {"F","A"}<=g.keys()]
                result[str(length)]["paired_F_minus_A_sha_ms"]=differences(diffs)
    return result

def differences(values):
    return dict(values=values,stats=stats(values),positive=sum(x>0 for x in values),negative=sum(x<0 for x in values))

def comparisons(data):
    out={}
    for length in SIZES:
        groups={}
        for d in data:
            if d["length"]==length:
                groups.setdefault(d["group"],{})[d["index"]]=d
        fields={"route_ms":lambda d:d["result"]["route_ms"],"rpc_ms":ms,
                "read_sha_ms":lambda d:d["result"]["route_phases_ms"]["sha_ms"],
                "native_ms":lambda d:d["result"]["native_restore_receipt"]["timings"]["restore_ms"]}
        out[str(length)]={}
        for name,get in fields.items():
            al=[];bl=[];control=[]
            for g in groups.values():
                if 0 not in g or 1 not in g:continue
                items={i["implementation"]:get(i) for i in (g[0],g[1])}
                al.append(items["stock"]);bl.append(items["candidate"])
                if 2 in g and 3 in g:control.append(get(g[2])-get(g[3]))
            out[str(length)][name]=dict(stock=stats(al),candidate=stats(bl),saved=differences([a-b for a,b in zip(al,bl)]),
                speed_ratio=stats([a/b for a,b in zip(al,bl)]),stock_repeat=differences(control))
    return out

def recoveries(record):
    st=record["manager"];native=record["native"];r=st["first_recovery"]
    assert r["replayed"]==0 and r["from_position"]==r["native_restore_receipt"]["n_restored"] and r["restore_tier"]=="host_ram"
    return dict(position=r["from_position"],model_ready_s=(native["native_ready_ns"]-native["open_start_ns"])/1e9,
        route_ms=r["route_ms"],native_ms=r["native_restore_receipt"]["timings"]["restore_ms"],
        recover_RPC_ms=(st["first_recovery_end_ns"]-st["first_recovery_start_ns"])/1e6,
        engine_open_to_manager_ready_s=(st["manager_ready_ns"]-native["open_start_ns"])/1e9,
        media=r["restore_tier"],filename=r["native_restore_receipt"]["filename"],bytes=r["native_restore_receipt"]["n_read"],old_replayed=0)

def report():
    baseline=intervals(True)
    with (E/"baseline/blocks.csv").open(newline="") as f:
        published=list(csv.DictReader(f))
    assert len(published)==len(baseline["blocks"])
    for old,new in zip(published,baseline["blocks"]):
        assert int(old["start"])==new["start"] and int(old["end"])==new["end"]
        assert abs(float(old["native_progress_tps"])-new["native_tps"])<1e-7
    g=dict(stages=[])
    cpu_data=lines(E/"dram.jsonl") if (E/"dram.jsonl").exists() else []
    for p in sorted(E.glob("turn-*.json"),key=lambda x:int(x.stem.split("-")[-1])):
        x=j(p);result=x["result"];t=result["timings"];goal=x["goal"];start=x["origin"]
        assert result["checkpoint"]["mode"]=="off" and result["processed"]==goal and t["cache_n"]==start and t["prompt_n"]==goal-start
        assert goal-start==32768 and x["first_progress"][0]["cache"]==start
        blocks=intervals(False,goal)
        for z in blocks["blocks"]:
            if not z["observed"]:continue
            rows=[q for q in cpu_data if q["status"]=="ok" and z["interior_start_unix"]<=q["unix"]-q["interval_seconds"] and q["unix"]<=z["interior_end_unix"]]
            z["DRAM_GBps"]={direction:stats([q[direction+"_bytes_per_second"]/1e9 for q in rows]) for direction in ("read","write")}
            z["dram_coverage"]=stats([q["running_fraction_min"] for q in rows]);z["dram_samples"]=len(rows)
        g["stages"].append(dict(start=start,goal=goal,new_tokens=t["prompt_n"],reused=t["cache_n"],wall_s=ms(x)/1000,native_prefill_s=t["prompt_ms"]/1000,
            native_prefill_tps=t["prompt_per_second"],blocks=blocks))
        samples=[r for r in lines(E/"host-samples.jsonl") if r["run"]==x["run"] and x["start"]["unix_ns"]/1e9<=r["unix"]<=x["end"]["unix_ns"]/1e9]
        g["stages"][-1]["resources"]=dict(samples=len(samples),
            minimum_available_GiB=min(r["available_kib"]/1024**2 for r in samples),
            peak_sampled_vram_MiB=max(r["gpu"]["vram_used_MiB"] for r in samples),
            peak_sampled_gpu_c=max(r["gpu"]["gpu_C"] for r in samples))
    if (E/"new-mark.json").exists():
        r=j(E/"new-mark.json");q=r["mark"];s=q["snapshot"];position=s["processed"]
        predicted=29776+40984*min(256,position)+1308*position+3840*(position//2)
        assert q["ram"]["bytes"]==s["image_bytes"]==predicted and q["ram"]["resident_pages"]==q["ram"]["total_pages"]
        old=j(E/"before-save.json")["prior"]
        assert r["after"]["resident_bytes"]-old["resident_bytes"]==predicted
        g.update(mark=q["mark"],position=position,sha=s["image_sha256"],bytes=predicted,ram_pages=q["ram"]["resident_pages"],
            mark_ms=ms(r),mark_phases=q["mark_phases_ms"],disk_before=old["resident_bytes"],disk_after=r["after"]["resident_bytes"],budget=old["budget"])
    if (E/"midpoint-decision.json").exists():g["decision"]=j(E/"midpoint-decision.json")
    if (E/"open-live.json").exists():g["initial"]=recoveries(j(E/"open-live.json"))
    if (E/"open-return.json").exists() and (E/"proof-return.json").exists():
        g["restored"]=recoveries(j(E/"open-return.json"))
        a=j(E/"proof-live.json");b=j(E/"proof-return.json")
        assert a["suffix"]==b["suffix"] and a["answer"]["content"]==b["answer"]["content"] and a["sha"]==b["sha"]==g["sha"]
        assert b["answer"]["timings"]["cache_n"]==g["position"] and b["answer"]["timings"]["prompt_n"]==len(b["suffix"])
        g.update(qa=numeric("proof-live","proof-return"),suffix=len(b["suffix"]),answer=b["answer"]["content"])
    out=dict(baseline=baseline,growth=g,edits={})
    if (E/"offline-components.jsonl").exists():out["offline"]=components(lines(E/"offline-components.jsonl"),True)
    if (E/"bench-trials.jsonl").exists():
        rows=lines(E/"bench-trials.jsonl");ids={v["sha256"]:(v["device"],v["inode"],v["bytes"]) for v in j(E/"scratch-ram.json")}
        epochs=set()
        for d in rows:
            v=d["result"];src=(v["diag"] if d["op"]=="A" else v)["source"];assert (src["dev"],src["ino"],src["bytes"])==ids[src["sha"]]
            if d["op"]=="A":
                rr=v["native_restore_receipt"]
                assert v["from_position"]==rr["n_restored"]==d["length"] and v["replayed"]==0 and v["restore_tier"]=="host_ram"
                assert rr["filename"]==".ram-"+src["sha"]+".slot" and rr["n_read"]==src["bytes"]
            epochs.add((d["epoch"],d["manager"]))
        assert len(epochs)==1
        out["components"]=components([d for d in rows if d["label"]=="components"])
        pairs=[d for d in rows if d["label"]=="paired"]
        if pairs:out["paired"]=comparisons(pairs)
        out["size_qa"]=[]
        for k in SIZES:
            for v in ("stock","candidate"):
                tag=f"qa-{k}-{v}"
                if (E/(tag+".json")).exists():
                    out["size_qa"].append(numeric("previous-"+("compare-ram" if k==32768 else "growth-live"),tag))
    for tag in ("edit-after","edit-at"):
        p=E/(tag+".json")
        if p.exists():
            a=j(p);v=a["result"];r=v["resume"]
            assert a["previous_length"]>v["common_prefix"] and len(v["checkpoint"]["attempt_positions"])==0 and r["from_position"]==65536
            out["edits"][tag]=dict(common=v["common_prefix"],restored=r["from_position"],old_replayed=r["old_replayed"],new_tokens=r["new_input"],
                tier=r["restore_tier"],image_verify_ms=r["verify_ms"],image_restore_ms=r["restore_ms"],image_route_ms=r["route_ms"],
                old_prefix_ready_ms=r["total_ms"],first_text_ms=(a["first"][0]["mono_ns"]-a["start"]["mono_ns"])/1e6,
                turn_ms=ms(a),generation_ms=v["timings"]["predicted_ms"])
    if (E/"final-retention.json").exists():out["final"]=j(E/"final-retention.json")
    return out

def export_tables(result):
    with (E/"prefill-blocks.csv").open("w",newline="") as file:
        writer=csv.writer(file)
        writer.writerow(("run","start","end","native_tok_s","receive_tok_s","gpu_samples","GPU_util_median_percent",
            "PCIe_rx_median_KB_s","PCIe_tx_median_KB_s","process_cpu_core_equivalents","IMC_read_median_GB_s","IMC_write_median_GB_s","IMC_samples"))
        groups=[("previous",result["baseline"]["blocks"])]
        groups.extend((f"to-{s['goal']}",s["blocks"]["blocks"]) for s in result["growth"]["stages"])
        for label,blocks in groups:
            for b in blocks:
                if not b["observed"]:continue
                dram=b.get("DRAM_GBps",{})
                writer.writerow((label,b["start"],b["end"],b["native_tps"],b["receive_tps"],b["gpu_samples"],
                    b["gpu"]["gpu_util"]["median"],b["gpu"]["pcie_rx_KB_s"]["median"],b["gpu"]["pcie_tx_KB_s"]["median"],
                    (b["cpu"] or {}).get("cores"),(dram.get("read") or {}).get("median"),(dram.get("write") or {}).get("median"),b.get("dram_samples")))
    if (E/"bench-trials.jsonl").exists():
        with (E/"hash-times.csv").open("w",newline="") as file:
            writer=csv.writer(file)
            writer.writerow(("phase","image_tokens","group","order","operation","backend","component_ms","thread_cpu_ms","total_operation_ms","rpc_ms","route_ms"))
            for d in lines(E/"bench-trials.jsonl"):
                component,cpu,wall,_=diagnostic(d,d["op"])
                writer.writerow((d["label"],d["length"],d["group"],d["index"],d["op"],d["implementation"],component,cpu,wall,ms(d),d["result"].get("route_ms")))

if __name__=="__main__":
    import sys
    if "--export" in sys.argv:rows_export()
    x=report()
    if "--write" in sys.argv:
        put(R/"SUMMARY.json",x);export_tables(x)
    else:assert j(R/"SUMMARY.json")==x
