"""Two linked fresh-backend measurements, one authorized prompt per backend."""
from unittest.mock import patch
import gzip
import shutil
import signal
import struct
from inputs import *
import x9ram_pilot as pilot

I=R/"instrument"
def until_end():return read(R/"deadline.json")["end_mono"]-time.monotonic()
def wait_json(directory,name,timeout):
    until=time.monotonic()+timeout
    while time.monotonic()<until:
        for fault in ("failed.json","boundary-error.json"):
            if (directory/fault).exists():raise RuntimeError(read(directory/fault))
        if (directory/name).exists():return read(directory/name)
        time.sleep(.05)
    raise TimeoutError(f"missing {name} in {directory}")
def tracer_env(directory):
    return {"CUDA_INJECTION64_PATH":str(I/"activity.so"),"X9_TRACE_DIR":str(directory)}
def proc(pid):
    p=Path("/proc")/str(pid)
    s=(p/"stat").read_text().rsplit(")",1)[1].split()
    return dict(at=stamp(),ticks_user=int(s[11]),ticks_sys=int(s[12]),tick_hz=os.sysconf("SC_CLK_TCK"),
                io=io(pid),cpu_allowed=sorted(os.sched_getaffinity(pid)))
def check_capture(cap):
    assert cap["rows"]>0 and cap["row_bytes"]==64 and cap["errors"]==cap["overflow"]==cap["dropped"]==0 and not cap["unexpected"],cap
def smoke():
    path=R/("smoke-"+str(time.time_ns()));private(path)
    ep={**os.environ,**tracer_env(path)}
    with (path/"log").open("wb") as out:
        out0=subprocess.run([str(I/"smoke")],env=ep,stdout=out,stderr=subprocess.STDOUT,timeout=90)
    if out0.returncode:
        raise RuntimeError(f"collector smoke failed, see {path}/log")
    data=wait_json(path,"complete.json",3);check_capture(data)
    kinds=data["types"];events=list(struct.iter_unpack("<8I4Q",(path/"activity.bin").read_bytes()))
    copy=[v for v in events if v[0]==kinds["copy"]];ks=[v for v in events if v[0]==kinds["kernel"]]
    assert any(v[1]==1 and v[10]==262144 for v in copy) and any(v[1]==2 and v[10]==262144 for v in copy) and ks
    assert all(data["armed"]<=v[8]<=v[9]<=data["stop"] for v in [*ks,*copy]),"CUPTI clock does not match monotonic"
    put(E/"smoke.json",dict(trace=data,names=read(path/"names.json"),gpu_records=ks+copy,host_api=sum(v[0] in (kinds["runtime"],kinds["driver"]) for v in events),
                         events=sum(v[0]==kinds["event"] for v in events),syncs=sum(v[0]==kinds["sync"] for v in events)))
def archive_trace(path):
    cap=wait_json(path,"complete.json",60)
    for n in ("complete","armed","names","loaded","boundary"):
        src=path/(n+".json")
        if src.exists():shutil.copyfile(src,E/("trace-"+n+".json"))
    raw=path/"activity.bin"
    assert raw.stat().st_size==cap["rows"]*64
    with raw.open("rb") as f,(E/"activity.bin.gz").open("xb") as dest,gzip.GzipFile(filename="",mode="wb",fileobj=dest,compresslevel=3,mtime=0) as gz:
        shutil.copyfileobj(f,gz,2**20)
    check_capture(cap)
    boundary=read(path/"boundary.json");inp=read(E/"input-trace.json")
    assert boundary["ids"]==inp["suffix"] and boundary["positions"]==list(range(BASE,BASE+LENGTH))
    assert sum(c["outputs"] for c in boundary["calls"])==1 and all(c["rc"]==0 for c in boundary["calls"])
    assert cap["armed"]<=boundary["lo"]<boundary["hi"]<=cap["stop"]
    put(E/"trace-file.json",dict(bytes=raw.stat().st_size,sha256=digest(raw),compressed_sha256=digest(E/"activity.bin.gz")))
def single(arm):
    trace=arm=="trace";run=R/"runs"/(arm+"-"+str(int(time.time())));directory=run/"capture"
    private(run)
    if trace:private(directory)
    original=pilot.prefill.cfg_for
    def config(threshold):
        cfg=original(threshold)
        assert "CUDA_INJECTION64_PATH" not in cfg["environment"] and "LD_PRELOAD" not in cfg["environment"]
        if trace:cfg["environment"].update(**tracer_env(directory),LD_PRELOAD=str(I/"boundary.so"))
        return cfg
    with patch.object(pilot.prefill,"cfg_for",config),sampling(run),engine(R,LIVE,run,geometry=G) as binding:
        ready=read(run/"READY.json");pid=ready["pid"]
        maps=(Path("/proc")/str(pid)/"maps").read_text()
        assert ("activity.so" in maps)==trace and ("boundary.so" in maps)==trace
        if trace:
            loaded=wait_json(directory,"loaded.json",15);assert loaded["pid"]==pid
            lib=read(I/"BUILD.json")
            expected={str((I/k).resolve()):lib["hashes"][k] for k in ("boundary.so","activity.so")}
            expected.update({k:v for k,v in lib["sdk"].items() if "/libcupti.so." in k})
            traced_backing=pilot.prefill.verify_backing(pid,expected)
        else:traced_backing={}
        with manager(LIVE,binding,run/"manager.log",checkpoint_mode="off",endpoint=P/"user-store"):
            s=read(run/"manager.startup.json");r=s["first_recovery"];rr=r["native_restore_receipt"]
            assert r["exact_head"] and r["from_position"]==rr["n_restored"]==BASE and r["replayed"]==0 and r["restore_tier"]=="host_ram"
            assert rr["filename"]==".ram-"+BASE_SHA+".slot" and rr["n_read"]==327846992
            put(E/("open-"+arm+".json"),dict(run=run.name,ready=ready,manager=s,tracer_libraries=traced_backing))
        unpriv(R/"inputs.py","prepare",arm,run,binding)
        if trace:
            (directory/"start").touch(exist_ok=False);wait_json(directory,"armed.json",35)
        before=proc(pid)
        try:
            unpriv(R/"inputs.py","send",arm,run,binding)
        finally:
            after=proc(pid)
            put(E/("proc-"+arm+".json"),dict(start=before,end=after))
            if trace:
                (directory/"stop").touch(exist_ok=False)
                archive_trace(directory)
def main():
    info=read(I/"BUILD.json")
    assert all(digest(I/n)==v for n,v in info["hashes"].items())
    assert all(digest(Path(n))==v for n,v in info["sdk"].items())
    assert read(R/"deadline.json")["boot"]==Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    s=point(LIVE,MARK);b=active(LIVE)
    assert b["name"]=="continue-dec01" and b["tokens"]==s["tokens"] and b["head"]==s["id"] and len(s["tokens"])==4*BASE and s["sha"]==BASE_SHA
    pins=read(E/"pins-start.json")
    assert pins["resident_file_bytes"]==801099760 and sum(len(c["marks"]) for c in pins["catalogs"])==8
    assert not (E/"dispatched-trace.json").exists()
    assert until_end()>650,"insufficient time for a fresh matched experiment and restoration"
    def expire(*_):raise TimeoutError("user's one-hour cap; return the normal backend")
    signal.signal(signal.SIGALRM,expire)
    signal.setitimer(signal.ITIMER_REAL,until_end()-240)
    with window(R,"96K-CUPTI"):
        try:
            smoke()
            for arm in ("control","trace"):
                if (E/("dispatched-"+arm+".json")).exists():
                    previous=read(E/("request-"+arm+".json"))
                    assert previous["answer"]["timings"]["prompt_n"]==LENGTH and previous["answer"]["timings"]["cache_n"]==BASE
                    continue
                single(arm)
        finally:
            signal.setitimer(signal.ITIMER_REAL,0)
if __name__=="__main__":main()
