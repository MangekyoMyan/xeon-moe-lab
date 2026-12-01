"""Identify the unsolicited full tensor copy, then test one extra split under the ORIGINAL deadline."""
from experiment import *
from trace_pair import wait
import gzip
def acquire():
    tag='after7-'+str(time.time_ns());run=R/'runs'/tag;d=run/'capture';out=E/'next';out.mkdir(exist_ok=False)
    pilot.private(run);pilot.private(d);orig=pilot.prefill.cfg_for
    def cfg(t):
        c=orig(t);c['environment'].update(X9_PAIR_LAB=str(run),X9_TRACE_DIR=str(d),X9_PAIR_NEXT_CONTROL=str(run/'fix'),
            X9_PAIR_FALLBACK_LOG=str(run/'fallback.tsv'),CUDA_INJECTION64_PATH=str(PRIOR/'instrument/activity.so'),LD_PRELOAD=str(R/'trace-hooks.so'))
        return c
    with patch.object(pilot.prefill,'cfg_for',cfg),pilot.engine(R/'next',R/'scratch-after7',run,geometry=G) as binding:
        n=Native(binding);ready=j(run/'READY.json');put(out/'ready.json',ready);put(E/(tag+'-ready.json'),ready)
        pilot.prefill.verify_backing(ready['pid'],{str(R/'trace-hooks.so'):hashfile(R/'trace-hooks.so'),str(PRIOR/'instrument/activity.so'):hashfile(PRIOR/'instrument/activity.so')})
        (run/'fix').write_text('0\n'); anchor=ready_prefix(n,run,'A');put(out/'anchor.json',anchor)
        assert (run/'fallback.tsv').stat().st_size>=0 if (run/'fallback.tsv').exists() else True
        wait(d,'loaded.json');(d/'start').touch();wait(d,'armed.json')
        measured={}
        try:
            for label,mode,switch in [('off','A',0),('old','U',0),('one-boundary','U',1)]:
                if rem()<170+20:raise TimeoutError('return margin for regular API')
                (run/'fix').write_text(str(switch)+'\n')
                p=run/'fallback.tsv';before=p.stat().st_size if p.exists() else 0
                case=request(n,run,label,mode,prefix+tail[:256],P0,anchor,count=1)
                if p.exists():
                    with p.open('rb') as f:f.seek(before); raw=f.read()
                else:raw=b''
                (case/'fallback.tsv').write_bytes(raw)
                raw=(d/('last-'+mode+'.f32')).read_bytes()
                assert len(raw)==129280*4 and raw==(E/'trace/last-A.f32').read_bytes()
                (case/'row-894.f32').write_bytes(raw)
                measured[label]=dict(work=str(case.relative_to(E)),first_pos=P0,fix=switch,equal_to_reference=True,default_logits=hashfile(case/'row-894.f32'))
                put(out/'cases.json',measured)
        finally:
            (d/'stop').touch()
            cap=wait(d,'complete.json',35)
            assert not any(cap[k] for k in ('errors','overflow','dropped','dropped_before','unexpected'))
            for name in ('complete.json','names.json','uploads.tsv','workspace.tsv','consumers.tsv','armed.json'):
                if (d/name).is_file():shutil.copyfile(d/name,out/name)
            with (d/'activity.bin').open('rb') as fin,(out/'activity.bin.gz').open('wb') as target,gzip.GzipFile(fileobj=target,filename='',mode='wb',compresslevel=4,mtime=0) as zout:shutil.copyfileobj(fin,zout,1<<20)
            put(out/'file.json',dict(raw_sha256=hashfile(d/'activity.bin'),run=tag))
def main():
    p=max(R.glob('WINDOW_PAIR-INTEGRATION-followup-*.json'),key=lambda f:f.name)
    while rem()>338:
        if j(p).get('restore_exception'):raise RuntimeError('previous maintenance needs attention')
        if not j(p)['restore_required']:break
        time.sleep(2)
    if rem()<=338:
        put(E/'next-admission.json',{'executed':False,'remaining_s':rem(),'minimum_s':338});print('time reserved for ordinary API',flush=True);return
    assert (E/'quality-complete.json').is_file() and (E/'trace-recomputed.json').is_file()
    put(E/'next-admission.json',{'executed':True,'remaining_s':rem(),'return_reserve_s':170})
    def expire(*_):raise TimeoutError('original deadline: restore ordinary API')
    signal.signal(signal.SIGALRM,expire)
    with pilot.window(R,'PAIR-ONE-BOUNDARY'):
        signal.setitimer(signal.ITIMER_REAL,rem()-170)
        try:acquire()
        finally:signal.setitimer(signal.ITIMER_REAL,0)
if __name__=='__main__':main()
