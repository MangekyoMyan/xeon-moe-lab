"""Record Linux counters for the identified private model at ten-second intervals."""
from study_common import *
from native import proc_id

def sample(run):
    ready=read(run/"READY.json")
    pid=ready["pid"]
    identity=read(run/"binding.json")["epoch"]
    if proc_id(pid)!=identity:
        return
    root=Path("/proc")/str(pid)
    fields=(root/"stat").read_text().rsplit(")",1)[1].split()
    status={}
    for line in (root/"status").read_text().splitlines():
        key=line.split(":",1)[0]
        if key in {"VmRSS","VmHWM","RssAnon","RssFile","VmLck","VmSwap"}:
            status[key]=int(line.split()[1])*1024
    counts={k:int(v) for k,v in (line.split(":") for line in (root/"io").read_text().splitlines())}
    if proc_id(pid)==identity:
        append(E/"proc.jsonl",dict(run=run.name,pid=pid,epoch=identity,mono_ns=time.monotonic_ns(),unix_ns=time.time_ns(),
               user_ticks=int(fields[11]),system_ticks=int(fields[12]),minor_faults=int(fields[7]),major_faults=int(fields[9]),
               clock_hz=os.sysconf("SC_CLK_TCK"),threads=int(fields[17]),status=status,io=counts,host=meminfo()))

def main():
    end=read(R/"DEADLINE.json")["hard_end_mono"]
    while time.monotonic()<end:
        for run in (R/"runs").glob("*"):
            if (run/"READY.json").exists() and not (run/"STOP.json").exists():
                try:sample(run)
                except (FileNotFoundError,ProcessLookupError):pass
        if list(R.glob("RESTORED_BOUNDED-CONTINUATION-*.json")):
            break
        time.sleep(10)

if __name__=="__main__":
    main()
