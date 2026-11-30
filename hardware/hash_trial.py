"""Crossed same-manager tests on independent file copies; the ordinary API has its own service window."""
from statistics import median
from scratch import *
from timed_window import clocks, seconds_left
from stream_sha_candidate import selftest
import signal

ORDERS=("RHAF","HFRA","FAHR","ARFH")
PRIOR=R.parent/"resident-restore-20261130"

def rowset(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]

def sample(root,run,binding,mpid):
    n=Native(binding)
    pid=read(run/"READY.json")["pid"]
    label="components"
    def request(req):
        return rpc(root,req,expected_pid=mpid)
    def move(size):
        b=active(root)
        if b["name"]=="b"+str(size):return
        t=clocks();reply=cmd(root,"checkout",name="b"+str(size))
        assert reply["from_position"]==size and reply["replayed"]==0 and reply["restore_tier"]=="host_ram"
        append(E/"bench-setup.jsonl",dict(phase=label,kind="checkout",length=size,start=t,end=clocks(),result=reply))
    def one(size,op,group,index,impl="stock"):
        if op=="A":
            begin=clocks()
            ticket=request(dict(op="ticket"))
            ticket_end=clocks()
            req=dict(op="recover",ticket=ticket["ticket"],trial_backend=impl,length=size)
        else:
            begin=ticket_end=None
            req=dict(op="trial-component",component=op,length=size)
        before=io(pid);t=clocks();v=request(req);end=clocks();after=io(pid)
        diag=v["diag"] if op=="A" else v
        loc=diag["source"];file=(root/"images"/(".ram-"+loc["sha"]+".slot"))
        assert (file.stat().st_dev,file.stat().st_ino)==(loc["dev"],loc["ino"])
        if op=="A":
            rr=v["native_restore_receipt"]
            assert rr["filename"]==file.name and rr["n_read"]==loc["bytes"] and rr["n_restored"]==size
            assert v["from_position"]==size and v["replayed"]==0 and v["restore_tier"]=="host_ram"
        data=dict(label=label,group=group,index=index,length=size,op=op,implementation=impl,ticket_start=begin,ticket_end=ticket_end,
                  start=t,end=end,result=v,epoch=n.epoch,manager=mpid,native=pid,native_io=idelta(before,after))
        append(E/"bench-trials.jsonl",data)
        return data
    def barrier(group):
        h=read(run/"health.json")
        last=h["recent_samples"][-1]
        sample={key:last[key] for key in ("unix","gpu","cpu_C","available_kib")}
        append(E/"bench-groups.jsonl",dict(label=label,group=group,at=clocks(),sample=sample,host=meminfo()))
    put(E/"bench-environment.json",dict(manager=request(dict(op="trial-env")),native_pid=pid,binding_geometry=n.geometry,
        initial=read(run/"bench.startup.json"),ready=read(run/"READY.json"),candidate_version=selftest()))
    for size in SIZES:
        move(size);t=clocks()
        rec=request(dict(op="trial-prepare",length=size))
        append(E/"bench-setup.jsonl",dict(phase="prepare",length=size,start=t,end=clocks(),result=rec))
        label="warmup"
        one(size,"A",-1,0)
    label="components"
    for group in range(8):
        if group>=4 and seconds_left()<320:break
        barrier(group)
        for size in (SIZES if group%2==0 else SIZES[::-1]):
            move(size)
            for i,op in enumerate(ORDERS[group%4]):
                one(size,op,group,i)
    data=[d for d in rowset(E/"bench-trials.jsonl") if d["label"]=="components"]
    test=True;decision={}
    for size in SIZES:
        cols={}
        for op in "AFRH":
            ds=[d["result"] for d in data if d["op"]==op and d["length"]==size]
            walls=[v["route_phases_ms"]["sha_ms"] if op=="A" else v["phase_ms"]["sha_ms"] if op=="F" else
                   (v["end"]["wall_ns"]-v["start"]["wall_ns"])/1e6 for v in ds]
            cols[op]=median(walls)
        # Only try a different sequential SHA implementation where hashing is the larger cost.
        test &= cols["H"]>cols["F"]*.60 and cols["R"]<cols["F"]*.40
        decision[str(size)]=cols
    put(E/"candidate-decision.json",dict(component_medians_ms=decision,try_streaming_gcrypt=test,
        reason="hash the same ordered bytes with a second system SHA-256 implementation when H>0.60F and R<0.40F",at=clocks()))
    label="paired"
    if test:
        for group in range(8):
            if seconds_left()<210 or (group>=4 and seconds_left()<240):break
            barrier(group)
            for size in (SIZES if group%2==0 else SIZES[::-1]):
                move(size)
                order=("stock","candidate") if (group+(size==65536))%2==0 else ("candidate","stock")
                for i,impl in enumerate(order):one(size,"A",group,i,impl)
                # Independent stock/stock jitter control, with the two controls adjacent.
                if group in (0,2,4,6):
                    one(size,"A",group,2,"stock");one(size,"A",group,3,"stock")
    label="qa"
    for size in SIZES:
        move(size)
        for impl in (("stock","candidate") if test else ("stock",)):
            one(size,"A",-1,0,impl)
            q=request(dict(op="trial-qa",implementation=impl))
            put(E/(q["tag"]+".json"),q)
            # Undo the direct diagnostic suffix while leaving the disposable logical head unchanged.
            one(size,"A",-1,1)
    put(E/"bench-pages-end.json",dict(pages={str(k):resident_pages((root/"images"/(".ram-"+point(root,"s"+str(k))["sha"]+".slot")).resolve()) for k in SIZES},
                                     buffers=request(dict(op="trial-free"))))

def release_scratch():
    # The live user's catalog and all its pins use different directories and inodes.
    if (E/"retry-pending.json").exists() and not (E/"retry-dispatched.json").exists():
        return
    with contextlib.closing(ro(SCRATCH)) as db:
        c=dict(db.execute("SELECT * FROM control").fetchone())
    from storage import Store
    from types import SimpleNamespace
    from resident import ResidentImages
    n=SimpleNamespace(images=SCRATCH/"images",compat=c["compat"],epoch=c["epoch"],limit=G.context)
    s=Store(SCRATCH,n,2*1024**3)
    try:
        receipts=[]
        for size in SIZES:
            label="s"+str(size);p=point(SCRATCH,label)
            if not s.ram.registered(p["sha"]):continue
            actual=s.ram.path(p["sha"])
            baseline=(LIVE/"images"/(".ram-"+p["sha"]+".slot")).resolve(strict=True)
            assert not os.path.samestat(actual.stat(),baseline.stat())
            with s.tx(): receipts.append(s.ram.release_reference(s,label))
            s.ram.cleanup()
        assert all(x["disk_backup_verified"] for x in receipts)
        put(E/"scratch-release.json",dict(receipts=receipts,disk=usage(SCRATCH),ram=s.ram.status(False)))
    finally:s.db.close()

def run(retry=False):
    if not list(R.glob("RESTORED_BOUNDED-CONTINUATION-*.json")):
        raise RuntimeError("the first maintenance window has not restored service")
    if seconds_left()<(340 if retry else 385):
        put(E/"bench-deferred.json",dict(seconds=seconds_left(),reason="time needed for two service transitions"));return
    unpriv(R/"scratch.py","warm")
    try:
        with window(R,"PAIRED-HASH-RETRY" if retry else "PAIRED-HASH"):
            def stop(*_):
                raise TimeoutError("conclude measurements and restore normal API within the operator's wall-clock limit")
            old=signal.signal(signal.SIGALRM,stop)
            signal.setitimer(signal.ITIMER_REAL,max(.01,seconds_left()-155))
            try:
                run_dir=R/"runs"/("paired-retry" if retry else "paired")
                with sampling(run_dir),engine(R,SCRATCH,run_dir,observed=True,geometry=G) as b:
                    private(run_dir/"trace/phase",False)
                    with manager(SCRATCH,b,run_dir/"bench.log",test_module=R/"bench_server.py",checkpoint_mode="off") as proc:
                        unpriv(__file__,"measure",run_dir,b,proc.pid)
                    if seconds_left()>205:
                        with manager(SCRATCH,b,run_dir/"edit.log",checkpoint_mode="fixed",checkpoint_interval=1048576):
                            unpriv(R/"edits.py",run_dir,b)
            finally:
                signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,old)
    finally:
        unpriv(__file__,"release")

if __name__=="__main__":
    if len(sys.argv)==1:run()
    elif sys.argv[1]=="measure":sample(SCRATCH,Path(sys.argv[2]),Path(sys.argv[3]),int(sys.argv[4]))
    elif sys.argv[1]=="release":release_scratch()
