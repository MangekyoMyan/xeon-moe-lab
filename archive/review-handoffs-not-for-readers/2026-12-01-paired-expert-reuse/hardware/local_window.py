"""Compare both adjacent groups under the existing guard; restore the normal service on all exits."""
from capture_run import *
INSTR=R/'instrument'
def run_guard(run):
    from x9ram_pilot import study
    study.guarded_child(run)
def launch(mode,cfg):
    run=R/'local-runs'/(mode+'-'+str(int(time.time())));private(run)
    work=run/'results';private(work)
    env=dict(cfg['environment'])
    assert 'LD_PRELOAD' not in env and 'CUDA_INJECTION64_PATH' not in env
    if mode in ('trace','memory'):
        cap=run/'activity';private(cap)
        env.update(CUDA_INJECTION64_PATH=str(INSTR/'activity.so'),X9_TRACE_DIR=str(cap))
        if mode=='memory':env['X9_PAIR_MEMORY']='1'
    exe=str(pilot.study.E/'build/bin/llama-server');args=cfg['command']
    norm=args[:args.index(exe)]
    shards=read(R/'BEFORE.json')['mapped_gguf_files']
    cmd=norm+[str(INSTR/'pair'),str(E),str(work),str(Path(shards[0]).parent),mode]
    put(run/'server-config.json',dict(command=cmd,environment=env));(run/'server-config.json').chmod(0o600)
    with (run/'guard.log').open('xb') as log:
        proc=subprocess.Popen([sys.executable,'-B',__file__,'guard',str(run)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:rc=proc.wait(timeout=min(540,remaining()-210))
        finally:
            if proc.poll() is None:proc.terminate();proc.wait(timeout=90)
    h=read(run/'health.json');rec=dict(run=run.name,status=h['status'],child=h['child_returncode'],rc=rc)
    put(E/(f'last-{mode}.json'),rec)
    if rc or h['status']!='exited' or h['child_returncode']!=0:raise RuntimeError(f"{mode}: inspect {run}/server.stderr.log")
    prov=read(work/'providers.json')
    expected=read(R/'BEFORE.json')['mapped_runtime_hashes']
    for key,path in prov.items():
        if key.startswith('ggml_'):
            assert digest(Path(path))==next(v for k,v in expected.items() if Path(k).name==Path(path).name)
    if mode in ('trace','memory'):
        trace=read(run/'activity/complete.json')
        assert trace['dropped']==trace['overflow']==trace['errors']==0 and not trace['unexpected']
    print(mode,run.name,"passed",flush=True)
def main(modes):
    assert list(R.glob('RESTORED_PAIR-GROUP1-*')) and not list(R.glob('RESTORE_FAILED*'))
    assert remaining()>380
    assert digest(INSTR/'pair')==read(INSTR/'pair-build.json')['files']['pair'] and digest(INSTR/'activity.so')==read(INSTR/'observer-build.json')['library']
    p=read(E/'fixture-plan.json');assert p['unique']==[123,113] and p['common']==80 and sum(p['separate_bytes'])==2849467392
    for mode in modes:
        old=E/f'last-{mode}.json'
        if old.exists() and read(old).get('rc')==0:raise RuntimeError(f"{mode} has a completed measurement")
    cfg=pilot.prefill.cfg_for(128);arm_timeout()
    with window(R,'TWO-GROUP-REUSE'):
        try:
            for mode in modes:
                assert mode in ('timed','trace','memory');launch(mode,cfg)
        finally:signal.setitimer(signal.ITIMER_REAL,0)
if __name__=='__main__':
    if sys.argv[1:2]==['guard']:run_guard(Path(sys.argv[2]))
    else:main(sys.argv[1:] or ['timed','trace','memory'])
