"""Audit every maintenance window, including the regular installed launcher."""
from study_common import *
import re

def main():
    original=read(R/"BEFORE.json")
    entry=read(E/"entry.json")
    paths=list(sorted(R.glob("WINDOW_*.json")))+[P/entry["window"]]
    windows=[]
    for path in paths:
        rec=read(path);assert rec["restore_required"] is False
        normal=read(path.with_name(path.name.replace("WINDOW_","RESTORED_")))
        assert normal["API_health"]=="ok" and normal["slots_idle"] and not normal["monitor_errors"] and not normal["active_alerts"]
        assert normal["config_sha256"]==original["config_sha256"] and normal["mapped_runtime_hashes"]==original["mapped_runtime_hashes"]
        windows.append(dict(label=path.stem,started=rec["started_unix"],finished=rec["finished_unix"],normal_pid=normal["pid"],
                            api_health="ok",normal_slot_idle=True,monitor_errors=normal["monitor_errors"],alerts=normal["active_alerts"]))
    windows.sort(key=lambda x:x["finished"]);native=[]
    active_runs=sorted((R/"runs").iterdir())+[P/"runs"/entry["run"]]
    for run in active_runs:
        ready=read(run/"READY.json");stop=read(run/"STOP.json");h=read(run/"health.json")
        assert stop["status"]=="stopped_by_request" and stop["returncode"]==stop["child_returncode"]==0
        assert h["limits"]["fan_percent"]==70 and h["initial_gpu"]["ecc"]=="Enabled" and abs(h["initial_gpu"]["limit_W"]-150)<.5
        assert ready["identity"]["batch_geometry"]==G.describe() and ready["identity"]["threads"]==[24,24] and ready["identity"]["offload_thresholds"]==[128,128]
        text=(run/"server.stderr.log").read_text(errors="replace")
        iq=re.search(r"IQ plan: complete (\d+) tensors, (\d+) selected expert projections, (\d+) bytes",text)
        budget=re.search(r"single-token layout, budget (\d+) MiB",text)
        assert iq and budget and int(iq[3])==127401984000 and int(budget[1])==122880
        last=h["recent_samples"][-1]["gpu"]
        native.append(dict(run=run.name,ready=ready,stop=stop,temperature_limits=h["limits"],power_limit_W=h["initial_gpu"]["limit_W"],
            gpu_ecc_delta=[last[k]-h["initial_gpu"][k] for k in ("ecc_single","ecc_double")],
            gpu_monitor_timeouts=h["gpu_monitor"]["timeout_count"],IQ=dict(budget_MiB=int(budget[1]),tensors=int(iq[1]),expert_projections=int(iq[2]),bytes=int(iq[3])),
            geometry=ready["identity"]["batch_geometry"]))
    put(R/"SERVICE.json",dict(normal_pid=windows[-1]["normal_pid"],normal_config_sha256=original["config_sha256"],normal_libraries=original["mapped_runtime_hashes"],
                               windows=windows,native=native,host_available_guard_GiB=64))
if __name__=="__main__":main()
