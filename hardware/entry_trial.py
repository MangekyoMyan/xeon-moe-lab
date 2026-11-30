"""Open the familiar installed entry, collect its actual startup receipt, and close normally."""
import signal
from study_common import *

def main():
    args=[str(P/"branch"),"open","--context-tokens","1048576","--ubatch-tokens","128","--text-only"]
    owner=R.stat()
    def cli(*opts):
        return subprocess.check_output([str(P/"branch"),*opts],cwd=P,text=True,user=owner.st_uid,group=owner.st_gid,extra_groups=[],timeout=150)
    before=json.loads(cli("--json","ram","status","--verify"))
    assert_pins_preserved(read(E/"pins-after-growth.json"),before)
    existing=set((P/"runs").glob("interactive-*"));windows=set(P.glob("WINDOW_BRANCH-CLI-*.json"))
    log=R/"entry-terminal.log";start=time.monotonic_ns()
    with log.open("x") as out:
        p=subprocess.Popen(args,cwd=P,stdout=out,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
        try:
            end=time.monotonic()+1800
            while p.poll() is None and time.monotonic()<end:
                if "Branch CLI ready" in log.read_text():break
                time.sleep(1)
            else:raise RuntimeError("regular CLI failed to reach readiness")
            ready_ns=time.monotonic_ns();(run,)=set((P/"runs").glob("interactive-*"))-existing
            initial=read(run/"manager.startup.json");receipt=initial["first_recovery"]
            assert receipt["exact_head"] and receipt["replayed"]==0 and receipt["from_position"]==65536 and receipt["restore_tier"]=="host_ram"
            state=json.loads(cli("--json","status"));branch=next(b for b in state["branches"] if b["id"]==state["ticket"]["branch"])
            assert branch["name"]=="continue-65536" and branch["processed"]==65536 and branch["last_replay_tokens"]==0
            current=json.loads(cli("--json","ram","status","--verify"));mark=next(x for x in current["marks"] if x["name"]=="prefix-65536")
            assert mark["disk_backup_verified"] and mark["ram_image_verified"] and mark["ram_restore_eligible"]
            actual=dict(command=args,initial=initial,engine=read(run/"READY.json"),run=run.name,branch=branch,
                        open_until_ready_polled_ms=(ready_ns-start)/1e6,active_mark=mark)
        finally:
            if p.poll() is None:p.send_signal(signal.SIGINT)
            rc=p.wait(timeout=700)
            if rc:raise RuntimeError(f"CLI exit {rc}; inspect its service receipt")
    (win,)=set(P.glob("WINDOW_BRANCH-CLI-*.json"))-windows
    actual.update(window=win.name,normal=read(P/win.name.replace("WINDOW_","RESTORED_"))["pid"])
    after=json.loads(cli("--json","ram","status","--verify"));assert_pins_preserved(before,after);assert before["resident_file_bytes"]==after["resident_file_bytes"]
    actual.update(after=after,text=cli("ram","status","--verify"))
    put(E/"entry.json",actual)
if __name__=="__main__":main()
