"""Recompute matching input bytes, native timings and conservation of the GPU timeline."""
from trace_analysis import *
from expert_sizes import match_sizes
from verify_edits import verify
from statistics import median
import csv

def summary(timeline,sizes):
    fix=read(E/"correction.json");edits=verify(BASE);assert edits==fix["verified_edits"]
    base=gzip.decompress((E/"base-65536.i32le.gz").read_bytes())+gzip.decompress((E/"base-65536-to-98304.i32le.gz").read_bytes())
    base_sha=hashlib.sha256(base).hexdigest();assert len(base)==4*98304
    arms={};seen=set();opening={}
    for name in ("control","trace"):
        inp=read(E/f"input-{name}.json");req=read(E/f"request-{name}.json");op=read(E/f"open-{name}.json")
        opened=op["manager"]
        initial=opened["first_recovery"];image=initial["native_restore_receipt"];ans=req["answer"]
        t=ans["timings"]
        assert inp["prefix_ids_sha256"]==base_sha and inp["prefix"]==98304 and len(inp["suffix"])==1024 and inp["total"]==99328
        assert hashlib.sha256(base+struct.pack("<1024i",*inp["suffix"])).hexdigest()==req["full_sha256"]==inp["full_sha256"]
        assert initial["replayed"]==0 and initial["from_position"]==image["n_restored"]==98304
        assert inp["source_image"]=="d179388f7839d9b2eda1c878f7ec60a4d018bced9bd93b27e91c3beace7b487f"
        assert image["filename"]==".ram-"+inp["source_image"]+".slot" and image["n_read"]==327846992
        assert initial["restore_tier"]=="host_ram" and initial["from_snapshot"]==inp["source_sid"]
        assert t["cache_n"]==98304 and t["prompt_n"]==1024 and t["predicted_n"]==1 and len(ans["sampled"])==1
        assert any(v.get("kind")=="prompt_progress" and v["cache"]==98304 for v in req["progress"])
        seen.add(req["epoch"]);opening[name]=op["ready"]["identity"]
        pc=read(E/f"proc-{name}.json");ps=pc["start"];pe=pc["end"]
        dur=(pe["at"]["mono_ns"]-ps["at"]["mono_ns"])/1e9
        ticks=pe["ticks_user"]+pe["ticks_sys"]-ps["ticks_user"]-ps["ticks_sys"]
        samples=[json.loads(line) for line in (E/"host-samples.jsonl").read_text().splitlines()]
        samples=[v for v in samples if v["run"]==op["run"] and req["start"]["unix_ns"]<=v["unix"]*1e9<=req["end"]["unix_ns"]]
        assert samples
        arms[name]=dict(reused=t["cache_n"],new=t["prompt_n"],native_prompt_ms=t["prompt_ms"],native_tps=t["prompt_per_second"],
              rpc_wall_ms=(req["end"]["mono_ns"]-req["start"]["mono_ns"])/1e6,returned_id=ans["sampled"][0],returned_text=ans["content"],
              restore_ms=initial["route_ms"],native_restore_ms=image["timings"]["restore_ms"],replayed=initial["replayed"],
              native_ready_s=(op["ready"]["native_ready_ns"]-op["ready"]["open_start_ns"])/1e9,run=op["run"],epoch=req["epoch"],
              cpu_process_cores_in_worker_window=ticks/pe["tick_hz"]/dur,proc_sample_seconds=dur,
              sensor_samples=len(samples),peak_sampled_vram_MiB=max(v["gpu"]["vram_used_MiB"] for v in samples),
              peak_sampled_gpu_C=max(v["gpu"]["gpu_C"] for v in samples),minimum_sampled_available_GiB=min(v["available_kib"] for v in samples)/1024**2,
              telemetry_medians={k:median(v["gpu"][k] for v in samples) for k in ("power_W","gpu_util","memory_util","sm_MHz","mem_MHz","pcie_rx_KB_s","pcie_tx_KB_s")})
    assert len(seen)==2 and opening["control"]==opening["trace"] and read(E/"input-control.json")==read(E/"input-trace.json")
    tt=read(E/"trace-boundary.json");inp=read(E/"input-trace.json")
    assert tt["ids"]==inp["suffix"] and tt["positions"]==list(range(98304,99328))
    assert len(tt["calls"])==1 and tt["calls"][0]["rc"]==0 and tt["calls"][0]["outputs"]==1
    traced=read(E/"request-trace.json")
    assert traced["start"]["mono_ns"]<=tt["lo"]<tt["hi"]<=traced["end"]["mono_ns"]
    control_record=read(E/"open-control.json");trace_record=read(E/"open-trace.json")
    assert not control_record["tracer_libraries"] and trace_record["tracer_libraries"]
    a=arms["control"];b=arms["trace"];g=timeline
    dirs=g["directions"];h=dirs["HtoD"];span=g["span_ns"]
    assert h["complete_bytes"]==sizes["HtoD_bytes"] and not any(v["partial_record_full_bytes"] for v in dirs.values())
    main=max(g["streams"],key=lambda s:g["streams"][s]["complete_bytes"].get("HtoD",0))
    kernels=g["kernel_names_by_summed_duration"];flash=[v for v in kernels if "flash_attn" in v["name"]]
    # The capture has only a single kernel stream and no overlapping kernels.
    flash_total=sum(v["sum_ns"] for v in flash)
    final=read(E/"final.json")
    assert final["API_health"]=="ok" and final["slots_idle"] and final["marks"]==8 and final["new_disk_images"]==0
    return dict(prefix=98304,suffix_length=1024,total_new_ids_evaluated=2048,input_sha256=inp["full_sha256"],source_image=inp["source_image"],arms=arms,
       traced_minus_control_prompt_ms=b["native_prompt_ms"]-a["native_prompt_ms"],
       traced_vs_control_time_percent=(b["native_prompt_ms"]/a["native_prompt_ms"]-1)*100,
       same_sample=(a["returned_id"],a["returned_text"])==(b["returned_id"],b["returned_text"]),
       gpu_span_ns=span,activity_ns=g["activity_ns"],percentages=g["percentages"],directions=dirs,
       main_stream=main,HtoD_bytes_on_main_pct=g["streams"][main]["complete_bytes"]["HtoD"]/h["complete_bytes"]*100,
       HtoD_observed_GBps_while_active=h["complete_bytes"]/h["union_ns"],HtoD_observed_GBps_whole_span=h["complete_bytes"]/span,
       flash_attention_families=flash,flash_kernel_record_ns_sum=flash_total,
       flash_top_variant_pct_of_kernel=100*kernels[0]["union_ns"]/g["kernel_union_ns"],
       flash_top_variant_pct_of_span=100*kernels[0]["union_ns"]/span,
       HtoD_bytes_matching_expert_size=sizes["bytes_matching_a_pattern"],HtoD_size_match_percent=sizes["fraction"]*100,
       HtoD_pinned_source_percent=sizes["HtoD_pinned_fraction"]*100,
       HtoD_padded_size_match_percent=sizes["padded_fraction"]*100,CUPTI_rows=g["capture_rows"],dropped=g["dropped"],
       event_records=g["events"],edit_verification=edits,retention=dict(marks=final["marks"],ram_bytes=final["ram_bytes"],
         all_previous_disk_images=final["disk_images"],active_branch=final["active"],normal_pid=final["normal_pid"],return_seconds=final["normal_return_after_s"]))
def tables(t):
    with (E/"timeline-1s.csv").open("w",newline="") as f:
        keys=list(t["one_second_bins"][0]);w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(t["one_second_bins"])
    with (E/"copy-sizes.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(("HtoD_bytes_per_record","records","bytes_total","compatible_expert_stride_count_padding"))
        for x in read(BASE/"COPY_SIZES.json")["all_sizes"]:
            w.writerow([x["copy_bytes"],x["records"],x["total_bytes"],json.dumps(x["eligible_patterns"],separators=(",",":"))])
if __name__=="__main__":
    t=read(BASE/"TIMELINE.json");s=read(BASE/"COPY_SIZES.json")
    write(BASE/"SUMMARY.json",summary(t,s));tables(t)
