"""Recompute clocks, media, exact token reuse, RAM checks and numerical controls from saved receipts."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
R=Path(__file__).resolve().parent
E=R/"evidence";SHA32="e5e7967102e53c700c8012e6883a985ca01d0074c4882f6723ab87bfc4a36763"
def read(p):return json.loads(p.read_bytes())
def rows(p):return [json.loads(v) for v in p.read_text().splitlines() if v]
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+"\n")
def export():
    dest=E/"rows";dest.mkdir(exist_ok=True);out=[]
    phases={"compare-ram","compare-disk","compare-cold","growth-live","growth-return"}
    for path in sorted((R/"runs").glob("*/trace/calls.jsonl")):
        for v in rows(path):
            if v["phase"] not in phases:continue
            rawpath=v.pop("logits_file",None)
            if rawpath:
                raw=path.parent/rawpath;h=sha(raw);outpath=dest/(h+".f32")
                if not outpath.exists():outpath.write_bytes(raw.read_bytes())
                assert raw.stat().st_size==129280*4 and sha(outpath)==h
                v["row_sha256"]=h
            out.append(dict(run=path.parent.parent.name,**v))
    (E/"native-calls.jsonl").write_text("".join(json.dumps(v,separators=(",",":"))+"\n" for v in out))
def numerics(source,others):
    data=rows(E/"native-calls.jsonl")
    def group(name):return [d for d in data if d["phase"]==name]
    a=group(source)
    assert a and all(d["rc"]==0 for d in a)
    results=[]
    for name in others:
        b=group(name);assert len(a)==len(b),(source,name)
        for x,y in zip(a,b):
            assert all(x.get(k)==y.get(k) for k in ("pos","input_ids","ubatches","outputs","row_sha256","rc")),(source,name,x["pos"][-1])
            if x.get("row_sha256"):assert sha(E/"rows"/(x["row_sha256"]+".f32"))==x["row_sha256"]
        results.append(dict(reference=source,compared=name,batches=len(a),full_vocab_rows=sum("row_sha256" in d for d in a),max_abs_error=0))
    return results
def summaries():
    trials=rows(E/"media.jsonl");measured=[d for d in trials if not d["numerical"]]
    assert len(measured)==15 and len(trials)==18
    assert len({d["epoch"] for d in trials})==2 and len({d["manager_pid"] for d in trials})==2
    before=read(E/"pins-before.json");after_media=read(E/"pins-after-media.json")
    def pins(v):return {(Path(c["catalog"]).name,m["name"]):(m["sha"],m["position"],m["bytes"]) for c in v["catalogs"] for m in c["marks"]}
    assert pins(before)==pins(after_media)
    seeds=[read(E/f"seed-{i}.json") for i in (0,1)]
    assert all(s["inode"]!=s["real_inode"] and s["sha"]==SHA32 for s in seeds)
    first=read(E/"first-opens.json");assert len(first)==2
    initials=[]
    for d in first:
        n=d["ready"];s=d["manager"];z=s["first_recovery"];f=z["native_restore_receipt"]
        assert s["initial_mode"]=="invalid" and z["replayed"]==0 and z["from_position"]==32768 and f["n_read"]==116296784
        assert f["filename"]==((".ram-" if d["tier"]=="ram" else "")+SHA32+".slot")
        initials.append(dict(tier=d["tier"],run=d["run"],model_ready_seconds=(n["native_ready_ns"]-n["open_start_ns"])/1e9,
                             manager_endpoint_ms=(s["endpoint_ready_ns"]-s["manager_start_ns"])/1e6,
                             initial_autorecover_route_ms=z["route_ms"],first_rpc_ms=(s["first_recovery_end_ns"]-s["first_recovery_start_ns"])/1e6,
                             native_ms=f["timings"]["restore_ms"],open_to_manager_ready_seconds=d["open_to_manager_ready_ms"]/1000))
    for d in trials:
        rec=d["restore"];v=d["turn"];native=rec["native_restore_receipt"]
        assert d["sha"]==SHA32 and rec["from_position"]==v["timings"]["cache_n"]==32768 and rec["replayed"]==0
        assert v["timings"]["prompt_n"]==len(d["suffix_ids"])==22 and native["n_read"]==116296784
        assert native["filename"]==((".ram-" if d["requested"]=="ram" else "")+SHA32+".slot")
        assert rec["restore_tier"]==("host_ram" if d["requested"]=="ram" else "disk")
        assert abs(rec["route_ms"]-sum(rec["route_phases_ms"].values()))<.001
        p=d["residency_before"]
        if d["effective"]=="cold":assert p["resident_pages"]==0
        elif d["effective"] in ("ram","disk"):assert p["resident_pages"]==p["total_pages"]==28393
        assert d["residency_after"]["resident_pages"]==28393
    assert len({d["turn"]["content"] for d in trials})==1 and len({tuple(d["suffix_ids"]) for d in trials})==1
    groups={}
    for tier in ("ram","disk","cold","partial-cold"):
        src=[d for d in measured if d["effective"]==tier]
        if not src:continue
        def med(get):return median(get(v) for v in src)
        rt=[d["restore"]["route_ms"] for d in src];ph=src[0]["restore"]["route_phases_ms"]
        groups[tier]=dict(n=len(src),routes_ms=rt,route_median_ms=median(rt),route_min_ms=min(rt),route_max_ms=max(rt),
             phases_medians_ms={k:med(lambda d:d["restore"]["route_phases_ms"][k]) for k in ph},
             native_median_ms=med(lambda d:d["restore"]["native_restore_receipt"]["timings"]["restore_ms"]),
             rpc_median_ms=med(lambda d:d["recover_rpc_ms"]),first_text_median_ms=med(lambda d:d["ttft_ms"]),
             turn_median_ms=med(lambda d:d["turn_ms"]),manager_read_bytes=[d["manager_io"]["read_bytes"] if d["manager_io"] else None for d in src],
             native_read_bytes=[d["native_io"]["read_bytes"] if d["native_io"] else None for d in src])
    paired={}
    for a,b in (("disk","ram"),("cold","disk")):
        differences=[]
        for i in range(5):
            values={d["effective"]:d["restore"]["route_ms"] for d in measured if d["tag"].startswith(f"b{i}-")}
            if a in values and b in values:differences.append(values[a]-values[b])
        if differences:paired[a+"_minus_"+b]=dict(individual_ms=differences,median_ms=median(differences))
    grown=read(E/"growth-turn.json");mark=read(E/"growth-mark.json");budget=read(E/"growth-budget.json")
    result=grown["answer"]
    assert result["turn_committed"] and result["processed"]==65536 and result["timings"]["cache_n"]==result["timings"]["prompt_n"]==32768
    assert grown["initial_checkout"]["from_snapshot"]==trials[0]["restore"]["from_snapshot"] and grown["initial_checkout"]["replayed"]==0
    peak=mark["mark"]["ram"];assert peak["resident_pages"]==peak["total_pages"]
    assert peak["bytes"]==mark["post_usage"]["resident_bytes"]-budget["prior_disk"]["resident_bytes"]
    progress=rows(E/"growth-progress.jsonl");gates={v.get("processed"):v for v in progress if v["kind"]=="prompt_progress"}
    blocks=[]
    for a in range(32768,65536,8192):
        b=a+8192
        if a in gates and b in gates:
            wall=(gates[b]["at_ns"]-gates[a]["at_ns"])/1e9
            clk=(gates[b]["time_ms"]-gates[a]["time_ms"])/1000
            blocks.append(dict(start=a,end=b,wall_seconds=wall,wall_tps=8192/wall,native_progress_seconds=clk,native_progress_tps=8192/clk))
        else:blocks.append(dict(start=a,end=b,wall_seconds=None,wall_tps=None,native_progress_seconds=None,native_progress_tps=None))
    proofs=[read(E/(k+".json")) for k in ("growth-live","growth-return")];startup=read(E/"open-growth-return.json")["manager"]["first_recovery"]
    assert proofs[0]["epoch"]!=proofs[1]["epoch"] and proofs[0]["suffix"]==proofs[1]["suffix"]
    assert proofs[0]["answer"]["sampled"]==proofs[1]["answer"]["sampled"] and proofs[0]["answer"]["content"]==proofs[1]["answer"]["content"]
    assert all(q["sha"]==peak["sha256"] and q["answer"]["timings"]["cache_n"]==65536 and q["answer"]["timings"]["prompt_n"]==len(q["suffix"]) for q in proofs)
    assert startup["from_position"]==65536 and startup["replayed"]==0 and startup["restore_tier"]=="host_ram"
    assert startup["native_restore_receipt"]["filename"]==".ram-"+peak["sha256"]+".slot"
    final=read(E/"pins-after-growth.json");assert pins(before).items()<=pins(final).items()
    assert final["resident_file_bytes"]==before["resident_file_bytes"]+peak["bytes"]
    assert all(m["disk_backup_verified"] and m["ram_image_verified"] and m["resident_pages"]==m["total_pages"] for c in final["catalogs"] for m in c["marks"])
    dat=rows(E/"host-samples.jsonl")
    sample_summary={}
    for run in sorted({v["run"] for v in dat}):
        grp=[v for v in dat if v["run"]==run]
        sample_summary[run]=dict(samples=len(grp),minimum_available_GiB=min(v["available_kib"] for v in grp)/1024**2,
             maximum_sampled_vram_MiB=max(v["gpu"]["vram_used_MiB"] for v in grp),max_gpu_C=max(v["gpu"]["gpu_C"] for v in grp))
    return dict(geometry=grown["geometry"],previous_image=SHA32,source_update_scope="Repeated warm 32768; file-cold verified separately; initial opens one per warm medium",
        first_opens=initials,media=groups,paired_differences=paired,
        media_numerics=numerics("compare-ram",("compare-disk","compare-cold")),
        growth=dict(restored_from=32768,processed=65536,new_tokens=32768,wall_seconds=(grown["end"]-grown["start"])/1e9,
                    native_prefill_seconds=result["timings"]["prompt_ms"]/1000,native_prefill_tps=result["timings"]["prompt_per_second"],
                    blocks=blocks,sha=peak["sha256"],bytes=peak["bytes"],predicted_bytes=budget["expected_new_bytes"],pages=peak["total_pages"],
                    mark_seconds=(mark["end"]-mark["start"])/1e9,mark_phases_ms=mark["mark"]["mark_phases_ms"],
                    disk_before=budget["prior_disk"]["resident_bytes"],disk_after=mark["post_usage"]["resident_bytes"],disk_pinned_before=budget["prior_disk"]["pinned_bytes"],
                    disk_pinned_after=mark["post_usage"]["pinned_bytes"],disk_budget=mark["post_usage"]["budget"],
                    host_ram_before=before["resident_file_bytes"],host_ram_after=final["resident_file_bytes"],remaining_pins=len(pins(final)),
                    restore_ms=startup["route_ms"],native_restore_ms=startup["native_restore_receipt"]["timings"]["restore_ms"],
                    old_replayed=0,followup_new=len(proofs[1]["suffix"]),followup_answer=proofs[1]["answer"]["content"],
                    numerical=numerics("growth-live",("growth-return",))),
        telemetry=sample_summary)
def csvs(result):
    with (E/"media-times.csv").open("w",newline="") as f:
        writer=csv.writer(f);writer.writerow(("tag","effective","native_pid","manager_pid","route_ms","candidate_ms","sha_ms","id_ms","other_ms","native_call_ms","native_reported_ms","rpc_ms","ttft_ms","turn_ms","pre_resident_pages","read_bytes_manager","read_bytes_native"))
        for d in rows(E/"media.jsonl"):
            if d["numerical"]:continue
            a=d["restore"];p=a["route_phases_ms"];writer.writerow((d["tag"],d["effective"],d["native_pid"],d["manager_pid"],a["route_ms"],p["catalog_candidates_ms"],p["sha_ms"],p["token_ids_ms"],p["selection_and_checks_other_ms"],p["restore_call_ms"],a["native_restore_receipt"]["timings"]["restore_ms"],d["recover_rpc_ms"],d["ttft_ms"],d["turn_ms"],d["residency_before"]["resident_pages"],d["manager_io"]["read_bytes"],d["native_io"]["read_bytes"]))
    with (E/"blocks.csv").open("w",newline="") as f:
        data=result["growth"]["blocks"];w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--export",action="store_true");p.add_argument("--write",action="store_true");a=p.parse_args()
    if a.export:export()
    v=summaries()
    if a.write:save(R/"SUMMARY.json",v);csvs(v)
    else:assert read(R/"SUMMARY.json")==v;print("Media, prefix reuse, RAM retention, native route and all full-vocabulary rows agree.")
