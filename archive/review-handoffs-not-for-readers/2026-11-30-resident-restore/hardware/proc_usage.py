"""Sample only the private growth process; its kernel VmHWM includes work before sampling began."""
from pathlib import Path
import json,time
from study_common import R,E,append,meminfo,read
from native import proc_id
def main():
    (run,)=list((R/"runs").glob("g0-*/READY.json"))
    ready=read(run);pid=ready["pid"];epoch=read(run.parent/"binding.json")["epoch"]
    while not (run.parent/"STOP.json").exists():
        try:
            if proc_id(pid)!=epoch:break
            fields={l.split(":",1)[0]:int(l.split()[1])*1024 for l in (Path("/proc")/str(pid)/"status").read_text().splitlines()
                    if l.split(":",1)[0] in {"VmRSS","VmHWM","VmLck","RssAnon","RssFile"}}
        except FileNotFoundError:break
        if fields:append(E/"process-memory.jsonl",dict(unix=time.time(),pid=pid,proc_bytes=fields,linux_bytes=meminfo()))
        time.sleep(15)
if __name__=="__main__":main()
