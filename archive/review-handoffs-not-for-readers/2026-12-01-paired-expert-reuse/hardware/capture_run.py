"""One real synthetic 1,024-ID prefill; the logical 98,304-token branch stays at its saved head."""
import fcntl
import signal
from unittest.mock import patch
from study_common import *
import x9ram_pilot as pilot

OLD=R.parent/"prefill-trace-20261201";MARK="prefix-98304";S=98304;L=1024
def remaining():return read(R/"deadline.json")["end_mono"]-time.monotonic()
def clock():return dict(mono_ns=time.monotonic_ns(),unix_ns=time.time_ns())
def arm_timeout(reserve=230):
    if remaining()<=reserve:raise TimeoutError("one-hour cap")
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError("study cutoff; restore normal API")))
    signal.setitimer(signal.ITIMER_REAL,remaining()-reserve)
def infer(run,binding):
    n=Native(binding);p=point(LIVE,MARK);a=active(LIVE);inp=read(OLD/"evidence/input-control.json")
    assert a["name"]=="continue-dec01" and a["head"]==p["id"] and a["tokens"]==p["tokens"] and n.compat==p["compat"]==inp["compat"]
    raw=p["tokens"]+pack(inp["suffix"]);assert len(raw)//4==S+L and hashlib.sha256(raw).hexdigest()==inp["full_sha256"]
    from native import unpack
    with contextlib.ExitStack() as st:
        for file in (n.socket.with_suffix(".writer.lock"),LIVE/"manager.lock",P/"user-store/manager.lock"):
            f=st.enter_context(file.open("a+b"));fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        events=[]
        def report(v):
            events.append(dict(**clock(),**v))
            if v.get("kind")=="prompt_progress" and (v["cache"]!=S or v["total"]!=S+L):raise RuntimeError("unexpected prefill boundary")
        n.on_progress=report
        (run/"capture/arm").touch(exist_ok=False)
        with (E/"capture-dispatched.json").open("x") as f:json.dump(dict(at=clock(),input_sha=inp["full_sha256"],epoch=n.epoch),f)
        start=clock();out=n.generate(unpack(raw),1,lambda t:None);end=clock()
        put(E/"capture-request.json",dict(start=start,end=end,input_sha=inp["full_sha256"],events=events,answer=out))
        assert out["timings"]["cache_n"]==S and out["timings"]["prompt_n"]==L
        assert a["tokens"]==active(LIVE)["tokens"]
def main():
    assert not (E/"capture-dispatched.json").exists()
    a=active(LIVE);p=point(LIVE,MARK);i=read(OLD/"evidence/input-control.json")
    assert a["head"]==p["id"] and a["tokens"]==p["tokens"] and p["sha"]==i["source_image"] and p["bytes"]==327846992
    assert read(E/"pins-start.json")["resident_file_bytes"]==801099760 and read(E/"inventory-start.json")[str(LIVE)]["usage"]["resident_bytes"]>0
    lib=R/"instrument/capture.so";assert digest(lib)==read(R/"instrument/capture-build.json")["library"]
    arm_timeout()
    with window(R,"PAIR-GROUP1"):
        try:
            run=R/"runs"/("capture-"+str(int(time.time())));private(run);private(run/"capture")
            original=pilot.prefill.cfg_for
            def cfg(threshold):
                c=original(threshold);assert "LD_PRELOAD" not in c["environment"]
                c["environment"].update(LD_PRELOAD=str(lib),X9_LAYER_DIR=str(run/"capture"));return c
            with patch.object(pilot.prefill,"cfg_for",cfg),sampling(run),engine(R,LIVE,run,geometry=G) as binding:
                ready=read(run/"READY.json")
                observer=pilot.prefill.verify_backing(ready["pid"],{str(lib):digest(lib)})
                with manager(LIVE,binding,run/"manager.log",checkpoint_mode="off",endpoint=P/"user-store"):
                    st=read(run/"manager.startup.json");r=st["first_recovery"]
                    assert r["from_position"]==S and r["replayed"]==0 and r["restore_tier"]=="host_ram" and r["exact_head"]
                    assert r["native_restore_receipt"]["filename"]==".ram-"+p["sha"]+".slot"
                    put(E/"capture-open.json",dict(run=run.name,ready=ready,initialize=st,observer=observer))
                unpriv(__file__,"infer",run,binding)
                cap=read(run/"capture/receipt.json");assert cap["rc"]==0 and cap["groups"]==8 and cap["activation_group"]==1 and not cap["faults"]
        finally:signal.setitimer(signal.ITIMER_REAL,0)
if __name__=="__main__":
    if len(sys.argv)==1:main()
    else:infer(Path(sys.argv[2]),Path(sys.argv[3]))
