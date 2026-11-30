"""Guard the detached layer replay, with the original thermal/power monitor and service restoration."""
import gzip
import shutil
from capture_run import *
INSTR=R/'instrument'
def run_guard(run):
    from x9ram_pilot import study
    study.guarded_child(run)
def launch(name,run,program,args,cfg,tracer=False):
    private(run);work=run/'results';private(work)
    env=dict(cfg['environment']);assert 'LD_PRELOAD' not in env
    if tracer:
        tr=run/'activity';private(tr)
        lib=OLD/'instrument/activity.so';assert digest(lib)==read(OLD/'instrument/BUILD.json')['hashes']['activity.so']
        env.update(CUDA_INJECTION64_PATH=str(lib),X9_TRACE_DIR=str(tr))
    norm=str(pilot.study.E/'build/bin/llama-server')
    cmd=cfg['command'];prefix=cmd[:cmd.index(norm)]
    if name=='positive':full=prefix+[str(program)]
    else:full=prefix+[str(program),str(E),str(work),str(Path(read(R/'BEFORE.json')['mapped_gguf_files'][0]).parent),name]
    put(run/'server-config.json',dict(command=full,environment=env));(run/'server-config.json').chmod(0o600)
    with (run/'guard.log').open('xb') as out:
        child=subprocess.Popen([sys.executable,'-B',__file__,'guard',str(run)],stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
        try:rc=child.wait(timeout=min(600,remaining()-210))
        finally:
            if child.poll() is None:child.terminate();child.wait(timeout=85)
    health=read(run/'health.json')
    put(E/('last-local-'+name+'.json'),dict(run=run.name,status=health['status'],child=health['child_returncode'],rc=rc))
    if rc or health['status']!='exited' or health['child_returncode']!=0:
        raise RuntimeError(f"local {name} failed; inspect {run}/server.stderr.log")
    if tracer:
        c=read(tr/'complete.json')
        assert c['errors']==c['dropped']==c['overflow']==0 and not c['unexpected']
    if name!='positive':
        before=read(R/'BEFORE.json');expected=before['mapped_runtime_hashes']
        for sym,path in read(work/'providers.json').items():
            if sym.startswith('ggml_'):
                required=next(v for k,v in expected.items() if Path(k).name==Path(path).name)
                assert digest(Path(path))==required
    return run
def main(names):
    assert list(R.glob('RESTORED_LAYER7-CAPTURE*')) and not list(R.glob('RESTORE_FAILED*'))
    assert read(E/'capture-request.json')['answer']['timings']['cache_n']==98304 and read(E/'layer-plan.json')['groups'][0]['unique']>0
    assert digest(INSTR/'local')==read(INSTR/'local-build.json')['files']['local']
    assert digest(INSTR/'positive')==read(INSTR/'positive-build.json')['sha256']
    if 'confirm' in names:assert digest(INSTR/'confirm')==read(INSTR/'confirm-build.json')['files']['confirm']
    assert remaining()>370
    cfg=pilot.prefill.cfg_for(128)
    arm_timeout()
    with window(R,'ONE-LAYER-AB'):
        try:
            for name in names:
                assert name in ('positive','timed','trace','confirm')
                run=R/'local-runs'/(name+'-'+str(int(time.time())))
                program=name if name in ('positive','confirm') else 'local'
                launch(name,run,INSTR/program,[],cfg,name in ('positive','trace'))
        finally:signal.setitimer(signal.ITIMER_REAL,0)
if __name__=='__main__':
    if sys.argv[1:2]==['guard']:run_guard(Path(sys.argv[2]))
    else:main(sys.argv[1:] or ['positive','timed','trace'])
