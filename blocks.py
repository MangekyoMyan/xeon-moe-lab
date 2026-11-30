"""Rebuild 8,192-token intervals from actual progress and interior monitoring samples."""
import json
from pathlib import Path
from statistics import median

E=Path(__file__).resolve().parent/"evidence"
def j(path):return json.loads(path.read_bytes())
def lines(path):return [json.loads(l) for l in path.read_text().splitlines() if l]
def stats(a):
    return dict(n=len(a),median=median(a),minimum=min(a),maximum=max(a)) if a else None
def intervals(previous,goal=None):
    old = E/"baseline"
    if previous:
        turn=j(old/"growth-turn.json"); mark=j(old/"growth-mark.json"); run=turn["run"]
        clock_lo=mark["mark"]["snapshot"]["created"]-mark["end"]/1e9
        clock_hi=mark["mark"]["snapshot"]["created"]-mark["start"]/1e9
        progress=lines(old/"growth-progress.jsonl")
        host=lines(old/"host-samples.jsonl");proc=lines(old/"process-memory.jsonl")
        first=32768; goal=65536
        mono=lambda v:v["at_ns"]
        def wall(v):return mono(v)/1e9+(clock_hi+clock_lo)/2
        method=dict(source="snapshot wallclock bracketed by the monotonic mark RPC; same-run fixed-offset estimate",
                    low_offset_s=clock_lo,high_offset_s=clock_hi,trim_each_boundary_s=8)
    else:
        turn=j(E/f"turn-{goal}.json");run=turn["run"];first=turn["origin"]
        progress=[r for r in lines(E/"progress.jsonl") if r["goal"]==goal]
        host=lines(E/"host-samples.jsonl");proc=lines(E/"proc.jsonl")
        mono=lambda v:v["mono_ns"]
        wall=lambda v:v["unix_ns"]/1e9
        method=dict(source="paired Unix and monotonic clocks at every progress event",trim_each_boundary_s=8)
    points={r["processed"]:r for r in progress if r.get("kind")=="prompt_progress"}
    selected=[]
    for start in range(first,goal,8192):
        end=start+8192
        if start not in points or end not in points:
            selected.append(dict(start=start,end=end,observed=False));continue
        a,b=points[start],points[end];t=(mono(b)-mono(a))/1e9;nt=(b["time_ms"]-a["time_ms"])/1000
        lo,hi=wall(a)+8,wall(b)-8
        h=[x for x in host if x["run"]==run and lo<=x["unix"]<=hi]
        m=[x for x in proc if (previous or x["run"]==run) and lo<=(x["unix"] if previous else x["unix_ns"]/1e9)<=hi]
        g={k:stats([x["gpu"][k] for x in h if isinstance(x["gpu"].get(k),(int,float))]) for k in
           ("gpu_util","memory_util","sm_MHz","mem_MHz","power_W","gpu_C","hbm_C","pcie_rx_KB_s","pcie_tx_KB_s","vram_used_MiB")}
        throttle={k:sum(x["gpu"]["throttling"].get(k)=="Active" for x in h) for k in {k for x in h for k in x["gpu"]["throttling"]}}
        cpu=None
        if not previous and len(m)>1:
            ticks=m[-1]["clock_hz"];elapsed=(m[-1]["mono_ns"]-m[0]["mono_ns"])/1e9
            cpu={key:(m[-1][key]-m[0][key])/ticks for key in ("user_ticks","system_ticks")}
            cpu=dict(user_s=cpu["user_ticks"],system_s=cpu["system_ticks"],sample_window_s=elapsed,
                     cores=(cpu["user_ticks"]+cpu["system_ticks"])/elapsed,
                     read_bytes=m[-1]["io"]["read_bytes"]-m[0]["io"]["read_bytes"],
                     write_bytes=m[-1]["io"]["write_bytes"]-m[0]["io"]["write_bytes"])
        proc_field="proc_bytes" if previous else "status"
        selected.append(dict(start=start,end=end,observed=True,receive_seconds=t,native_seconds=nt,receive_tps=8192/t,native_tps=8192/nt,
               interior_start_unix=lo,interior_end_unix=hi,gpu_samples=len(h),gpu=g,throttling_active_samples=throttle,
               available_GiB=stats([x["available_kib"]/1024**2 for x in h]),proc_samples=len(m),
               rss_GiB=stats([x[proc_field]["VmRSS"]/2**30 for x in m]),cpu=cpu))
    return dict(clock=method,blocks=selected)

if __name__=="__main__":
    prefix=intervals(True)
    print(json.dumps(prefix,indent=2))
