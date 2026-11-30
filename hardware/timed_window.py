"""One guarded maintenance window bounded by the operator's one-hour wall-clock allowance."""
import signal
from study_common import *

SOURCE_POS = 65536
SOURCE_NAME = "prefix-65536"
EXPECTED = "c46e95f170781ee0f2d7868307b9485b8a2edf2f3135d842e8863d4c35c43802"
BRANCH = "continue-dec01"
ENDPOINT = P/"user-store"

def clocks():
    return dict(mono_ns=time.monotonic_ns(), unix_ns=time.time_ns())

def seconds_left():
    return read(R/"DEADLINE.json")["hard_end_mono"] - time.monotonic()

def start():
    d = read(R/"DEADLINE.json")
    assert d["boot"] == Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    inv = read(E/"initial-inventory.json")[str(LIVE)]
    src = point(LIVE,SOURCE_NAME)
    head = active(LIVE)
    assert head["name"]=="continue-65536" and head["head"]==src["id"] and src["sha"]==EXPECTED
    assert head["tokens"]==src["tokens"] and len(src["tokens"])//4==SOURCE_POS
    assert all(b["name"]!=BRANCH for b in inv["branches"])
    assert len([m for c in read(E/"initial-pins.json")["catalogs"] for m in c["marks"]])==7
    assert all(m["name"] not in ("prefix-98304","prefix-131072") for m in inv["marks"])
    assert not (E/"growth-dispatched.json").exists()
    def deadline(_sig, _frame):
        raise TimeoutError("operator time limit; restore original service now")
    with window(R,"BOUNDED-CONTINUATION"):
        previous=signal.signal(signal.SIGALRM, deadline)
        signal.setitimer(signal.ITIMER_REAL,max(.01, seconds_left()-260))
        try:
            for part in ("live","return"):
                if part=="return" and seconds_left()<415:
                    put(E/"return-deferred.json",dict(reason="remaining maintenance time",seconds=seconds_left()))
                    break
                position=SOURCE_POS if part=="live" else read(E/"new-mark.json")["mark"]["snapshot"]["processed"]
                run=R/"runs"/part
                with sampling(run),engine(R,LIVE,run,observed=True,geometry=G) as b:
                    private(run/"trace/phase",False)
                    with manager(LIVE,b,run/"manager.log",checkpoint_mode="off",endpoint=ENDPOINT):
                        rec=read(run/"manager.startup.json")
                        detail=rec["first_recovery"]
                        assert detail["replayed"]==0 and detail["from_position"]==position and detail["restore_tier"]=="host_ram"
                        put(E/("open-"+part+".json"),dict(manager=rec,native=read(run/"READY.json"),at=clocks()))
                        if part=="live":
                            unpriv(R/"growth.py","grow",run,b)
                    unpriv(R/"growth.py","proof-"+part,run,b)
        finally:
            signal.setitimer(signal.ITIMER_REAL,0)
            signal.signal(signal.SIGALRM,previous)

if __name__=="__main__":
    start()
