"""Verify initial images and the public service after every private process has closed."""
from inventory import inventory
from timed_window import *

def main():
    assert read(E/"secondary-state.json")["stage"]=="ended"
    windows=[];before=read(R/"BEFORE.json")
    for path in sorted(R.glob("WINDOW_*.json")):
        v=read(path)
        assert v["restore_required"] is False
        recovery=read(path.with_name(path.name.replace("WINDOW_","RESTORED_")))
        assert recovery["API_health"]=="ok" and recovery["config_sha256"]==before["config_sha256"]
        assert recovery["mapped_runtime_hashes"]==before["mapped_runtime_hashes"] and not recovery["active_alerts"]
        windows.append(dict(name=path.stem,start=v["started_unix"],end=v["finished_unix"],normal_pid=recovery["pid"],health=recovery["API_health"]))
    assert windows
    live_path=R/("LIVE-"+str(time.time_ns())+".json")
    subprocess.run(["/usr/bin/python3","-I",str(R.parent/"results-review-20261124/tools/check_live_identity.py"),str(live_path),
        "--expected",str(R.parent/"results-review-20261124/reference/EXPECTED_NORMAL_24_24.json")],check=True,stdout=subprocess.DEVNULL)
    live=read(live_path)
    if (R/"FINAL_LIVE.json").exists() and not (R/"INTERIM_LIVE.json").exists():
        (R/"FINAL_LIVE.json").rename(R/"INTERIM_LIVE.json")
    live_path.replace(R/"FINAL_LIVE.json")
    assert live["config_sha256"]==before["config_sha256"] and live["mapped_runtime_hashes"]==before["mapped_runtime_hashes"]
    assert live["API_health"]=="ok" and live["slots_idle"] and not live["active_alerts"] and not live["monitor_errors"]
    private_runs=[]
    for run in sorted((R/"runs").iterdir()):
        stop=read(run/"STOP.json");h=read(run/"health.json")
        assert stop["returncode"]==stop["child_returncode"]==0 and stop["status"]=="stopped_by_request"
        assert h["initial_gpu"]["ecc"]=="Enabled" and h["initial_gpu"]["limit_W"]==150 and h["limits"]["fan_percent"]==70
        private_runs.append(dict(name=run.name,stop=stop,ready=read(run/"READY.json"),limits=h["limits"],
                                initial_watts=h["initial_gpu"]["limit_W"],initial_ecc=h["initial_gpu"]["ecc"]))
    old=read(E/"initial-pins.json")
    owner=R.stat()
    now=json.loads(subprocess.check_output([str(P/"branch"),"--json","ram","status","--verify"],cwd=P,
        user=owner.st_uid,group=owner.st_gid,extra_groups=[],text=True,timeout=40))
    assert_pins_preserved(old,now);put(E/"final-pins.json",now)
    iv=read(E/"initial-inventory.json");nv=inventory();put(E/"final-inventory.json",nv)
    def blobs(x):return {(v["sha"],v["bytes"]) for v in x["usage"]["blobs"]}
    old_count=sum(len(blobs(x)) for x in iv.values())
    assert iv.keys()==nv.keys()
    for name in iv:
        assert blobs(iv[name])<=blobs(nv[name])
        for old_name in iv[name]["branches"]:
            new_b=next(b for b in nv[name]["branches"] if b["id"]==old_name["id"])
            assert new_b==old_name
        assert all(m in nv[name]["marks"] for m in iv[name]["marks"])
    expected=read(E/"new-mark.json")["mark"]["snapshot"] if (E/"new-mark.json").exists() else None
    ram0=old["resident_file_bytes"];ram1=now["resident_file_bytes"];mark_count=sum(len(c["marks"]) for c in now["catalogs"])
    if expected:
        p=point(LIVE,"prefix-"+str(expected["processed"]));active_b=active(LIVE)
        assert active_b["name"]==BRANCH and active_b["head"]==p["id"] and active_b["tokens"]==p["tokens"]
        assert len(blobs(nv[str(LIVE)])-blobs(iv[str(LIVE)]))==1
        assert ram1-ram0==expected["image_bytes"]
        assert mark_count==8
    deadline=read(R/"DEADLINE.json")
    end=max(x["end"] for x in windows)
    assert end<deadline["hard_end_unix"]
    d=dict(active_branch=active(LIVE)["name"],old_named_retained=sum(len(c["marks"]) for c in old["catalogs"]),marks=mark_count,
           ram_before=ram0,ram_after=ram1,all_pages_and_full_hash_and_ids=True,all_initial_disk_blobs_retained=old_count,
           initial_branch_unchanged=True,added_blobs=sum(len(blobs(x)) for x in nv.values())-old_count,
           service="ok",normal_pid=live["pid"],profile=live["config_sha256"],normal_libraries=live["mapped_runtime_hashes"],
           windows=windows,until_normal_s=end-deadline["start_unix"],within_time=end<deadline["hard_end_unix"],
           dedicated_engines=private_runs,deadline=deadline,final_verification=clocks())
    put(E/"final-retention.json",d)
    print("normal",live["pid"],"RAM images",mark_count,"initial disk blobs",old_count,"seconds to return",round(d["until_normal_s"],2))
if __name__=="__main__":
    if sys.argv[1:]==["--when-ended"]:
        while seconds_left()>0:
            state=E/"secondary-state.json"
            try:
                if state.exists() and read(state)["stage"]=="ended":break
            except json.JSONDecodeError:
                pass
            time.sleep(2)
        else:raise TimeoutError("operator deadline before final audit")
    main()
