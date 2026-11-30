"""Read-only verification after the guarded window, including every original blob and named RAM image."""
from inputs import *
from inventory import inventory
def main():
    windows=[]
    initial=read(R/"BEFORE.json")
    for path in sorted(R.glob("WINDOW_96K-CUPTI-*.json")):
        v=read(path);assert v["restore_required"] is False
        normal=read(path.with_name(path.name.replace("WINDOW_","RESTORED_")))
        assert normal["API_health"]=="ok" and normal["config_sha256"]==initial["config_sha256"]
        assert normal["mapped_runtime_hashes"]==initial["mapped_runtime_hashes"]
        windows.append(dict(name=path.name,start=v["started_unix"],end=v["finished_unix"],pid=normal["pid"]))
    assert windows
    owner=R.stat()
    pins=json.loads(subprocess.check_output([str(P/"branch"),"--json","ram","status","--verify"],cwd=P,
        user=owner.st_uid,group=owner.st_gid,extra_groups=[],text=True,timeout=70))
    old=read(E/"pins-start.json");assert_pins_preserved(old,pins);assert_pins_preserved(pins,old)
    assert old["resident_file_bytes"]==pins["resident_file_bytes"]==801099760
    put(E/"pins-final.json",pins)
    old_inv=read(E/"inventory-start.json");new_inv=inventory();assert set(old_inv)==set(new_inv)
    put(E/"inventory-final.json",new_inv)
    for key,x in old_inv.items():
        y=new_inv[key]
        assert x["branches"]==y["branches"] and x["marks"]==y["marks"] and x["usage"]==y["usage"] and x["compat"]==y["compat"]
        assert [{k:v for k,v in t.items() if k!="used"} for t in x["blobs"]]==[{k:v for k,v in t.items() if k!="used"} for t in y["blobs"]]
    s=point(LIVE,MARK);a=active(LIVE)
    assert a["head"]==s["id"] and a["tokens"]==s["tokens"] and a["name"]=="continue-dec01" and s["sha"]==BASE_SHA
    raw=R/("normal-live-"+str(time.time_ns())+".json")
    subprocess.run(["/usr/bin/python3","-I",str(R.parent/"results-review-20261124/tools/check_live_identity.py"),str(raw),
        "--expected",str(R.parent/"results-review-20261124/reference/EXPECTED_NORMAL_24_24.json")],check=True,stdout=subprocess.DEVNULL)
    final=read(raw);assert final["API_health"]=="ok" and final["slots_idle"] and not final["active_alerts"] and not final["monitor_errors"]
    assert final["mapped_runtime_hashes"]==initial["mapped_runtime_hashes"] and final["config_sha256"]==initial["config_sha256"]
    raw.replace(R/"FINAL_LIVE.json")
    native_stops=[]
    for r in sorted((R/"runs").iterdir()):
        stop=read(r/"STOP.json");info=read(r/"health.json")
        assert stop["returncode"]==stop["child_returncode"]==0 and stop["status"]=="stopped_by_request"
        assert info["limits"]["fan_percent"]==70 and info["initial_gpu"]["ecc"]=="Enabled" and info["initial_gpu"]["limit_W"]==150
        native_stops.append(dict(run=r.name,stop=stop,limits=info["limits"],power_limit_W=info["initial_gpu"]["limit_W"],
                                 gpu_ecc=info["initial_gpu"]["ecc"],samples_available=len(info["recent_samples"])))
    deadline=read(R/"deadline.json")
    end=windows[-1]["end"]
    assert end<deadline["deadline"]
    result=dict(windows=windows,normal_pid=final["pid"],config_sha256=final["config_sha256"],API_health=final["API_health"],
        slots_idle=final["slots_idle"],original_libraries=final["mapped_runtime_hashes"],alerts=final["active_alerts"],monitor_errors=final["monitor_errors"],
        marks=sum(len(c["marks"]) for c in pins["catalogs"]),ram_bytes=pins["resident_file_bytes"],
        disk_images=sum(len(v["usage"]["blobs"]) for v in new_inv.values()),new_disk_images=0,original_branches_and_ids=True,
        active=a["name"],mark=MARK,sid=s["id"],position=len(s["tokens"])//4,sha=s["sha"],native_stops=native_stops,
        deadline=deadline,normal_return_after_s=end-deadline["start"],verified_unix=time.time())
    put(E/"final.json",result);print(result["normal_pid"],result["marks"],result["disk_images"],result["normal_return_after_s"])
if __name__=="__main__":
    if sys.argv[1:]==["--after-window"]:
        while time.monotonic()<read(R/"deadline.json")["end_mono"]:
            vs=list(R.glob("WINDOW_96K-CUPTI-*.json"))
            try:
                if vs and all(read(p).get("restore_required") is False for p in vs):break
            except json.JSONDecodeError:pass
            time.sleep(3)
        else:raise TimeoutError("maintenance deadline before audit")
    main()
