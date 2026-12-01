from driver import *
import gzip

def timed():
    orders=load(ROOT/'PLAN.json')['timing_orders']
    with engine('timing') as (n,run):
        a=anchor(n,run)
        for m in 'ASU':run_case(n,run,'warm-'+m,m,prefix+suffix[:256],a,pair=m!='A')
        outcomes=[]
        for i,block in enumerate(orders):
            for m in block:
                trial=run_case(n,run,f'b{i}-{m}',m,prefix+suffix[:256],a,pair=m!='A')
                outcomes.append(load(trial/'request.json')['reply']['sampled'])
        assert len(outcomes)==18 and len({tuple(x) for x in outcomes})==1
        marker('timing-pass',run,anchor=a,orders=orders,individual_trials=18,all_sampled=outcomes[0])

def await_receipt(directory,filename,seconds=50):
    end=time.monotonic()+seconds
    while time.monotonic()<end:
        if (directory/'failed.json').is_file():raise RuntimeError(load(directory/'failed.json'))
        if (directory/filename).exists():return load(directory/filename)
        time.sleep(.05)
    raise TimeoutError(str(directory/filename))

def stop_trace(d,dest):
    (d/'stop').touch(exist_ok=False)
    cap=await_receipt(d,'complete.json')
    assert cap['row_bytes']==64 and (d/'activity.bin').stat().st_size==cap['rows']*64
    assert not any(cap[k] for k in ('overflow','errors','dropped','dropped_before','unexpected')),cap
    for name in ('complete.json','loaded.json','armed.json','names.json'):
        shutil.copyfile(d/name,dest/name)
    with (d/'activity.bin').open('rb') as inp,(dest/'activity.bin.gz').open('xb') as outf,gzip.GzipFile(filename='',fileobj=outf,mode='wb',mtime=0,compresslevel=3) as gz:
        shutil.copyfileobj(inp,gz,1024**2)
    return dict(raw_sha256=digest(d/'activity.bin'),compressed_sha256=digest(dest/'activity.bin.gz'),rows=cap['rows'])

def traced():
    design=load(ROOT/'PLAN.json');labels=design['trace_order']
    with engine('trace',trace=True) as (n,run):
        a=anchor(n,run)
        for m in 'ASU':run_case(n,run,'warm-'+m,m,prefix+suffix[:256],a,pair=m!='A')
        dest=E/'trace';dest.mkdir(exist_ok=False)
        d=run/'capture'
        assert await_receipt(d,'loaded.json')['pid']==load(run/'READY.json')['pid']
        (d/'start').touch(exist_ok=False);armed=await_receipt(d,'armed.json')
        assert armed['enabled']
        cases={}
        try:
            for label in labels:
                m=label[0]
                p=run_case(n,run,label,m,prefix+suffix[:256],a,pair=m!='A')
                row=d/('last-'+m+'.f32')
                assert row.stat().st_size==129280*4
                shutil.copyfile(row,p/'row-894.f32')
                assert row.read_bytes()==(OLD/'share/evidence/trace/last-A.f32').read_bytes()
                cases[label]=dict(mode=m,case=str(p.relative_to(E)),row_sha256=digest(row))
        finally:
            info=stop_trace(d,dest)
        # The module keeps detailed range rows in RAM until the GPU observer has stopped.
        (d/'export').touch();previous.restore(n,a,prefix);previous.put_control(run,'A',-1,False)
        assert n.replay(pack(prefix+suffix[:1]),True)==1
        assert (d/'exported').is_file()
        for name in ('uploads.tsv','consumers.tsv','workspace.tsv','host-phases.tsv','exported'):
            shutil.copyfile(d/name,dest/name)
        save(dest/'file.json',dict(**info,run=run.name,labels=labels,cases=cases,thread_id='linux-system',anchor=a))
        marker('trace-pass',run,labels=labels,rows=info['rows'])

def allocations():
    dest=E/'allocations';dest.mkdir(exist_ok=False);samples=[]
    with engine('allocations',memory=True) as (n,run):
        d=run/'capture';armed=await_receipt(d,'armed.json')
        assert armed['enabled']==[load(ROOT/'PLAN.json')['memory_activity_kind']]
        def mark(label):samples.append(dict(label=label,ns=time.monotonic_ns(),process=proc_memory(load(run/'READY.json')['pid'])))
        mark('ready')
        a=anchor(n,run);mark('anchor_saved')
        for m in 'ASU':
            run_case(n,run,'memory-'+m,m,prefix+suffix[:256],a,pair=m!='A')
            mark('after_'+m)
        checkpoint=previous.canonical(n,prefix+suffix[:256]);mark('after_save_895')
        previous.restore(n,checkpoint,prefix+suffix[:256]);mark('after_restore_895')
        n.erase();mark('after_erase')
        info=stop_trace(d,dest)
        save(dest/'file.json',dict(**info,run=run.name,checkpoints=samples,
             begin=armed['mono_ns'],scope='from CUPTI arming during CUDA initialization until last post-erase checkpoint, before worker teardown'))
        marker('allocations-pass',run,rows=info['rows'])
