"""One private slot per phase, with positive identity checks before sending synthetic tokens."""
from lab import *
import contextlib
import os
import shutil
import struct
import time
from unittest.mock import patch

import experiment as previous
import pilot_pair as pilot
from native import Native, pack, check_image_file
from slot_geometry import SlotGeometry

previous.R=ROOT
previous.E=E
G=SlotGeometry(1048576,128,True)
P=639
fixture=load(OLD/'share/evidence/inputs.json')
prefix=fixture['prefix']
suffix=fixture['suffix']
future=fixture['changed']
resume_suffix=fixture['restore_suffix']
assert len(prefix)==P and len(suffix)==len(future)==512 and len(resume_suffix)==7
assert prefix==previous.prefix and suffix==previous.tail and future==previous.variant
assert suffix[:128]==future[:128] and suffix[128:256]!=future[128:256]
def as_ids_hash(ids):return hashlib.sha256(pack(ids)).hexdigest()
def remaining():return load(ROOT/'deadline.json')['monotonic_end']-time.monotonic()
def marker(name,run,**extra):
    save(E/(name+'.json'),dict(run=run.name,build=digest(PHYSICAL/'libllama.so.0.8.0'),scheduler=BASE_FIXED,plan_sha256=digest(ROOT/'PLAN.json'),**extra))
def require_time(seconds=30):
    if remaining() < 245+seconds:raise TimeoutError('time reserved for return to ordinary service')
def proc_memory(pid):
    info=Path(f'/proc/{pid}/status').read_text().splitlines()
    keys=('VmRSS','VmHWM','VmLck','VmPin','Cpus_allowed_list','Mems_allowed_list')
    return {k:next((line.split(':',1)[1].strip() for line in info if line.startswith(k+':')),None) for k in keys}
def write_policy(run,arm,first=-1,diagnostic=False,measure=False):
    mode={'A':'A','F':'U','R':'U'}[arm]
    temp=run/'control.tmp'
    temp.write_text(f'{mode} {first} {int(diagnostic)} {int(arm=="R")} {int(measure)}\n')
    temp.replace(run/'control')
def policy(n,run,arm,at=P,diagnostic=False,measure=False):
    write_policy(run,arm,at,diagnostic,measure)
    assert (run/'boundary-on').read_bytes()==b'1\n'
    assert n.identity['arithmetic_libraries']['libllama.so.0.8.0']==digest(PHYSICAL/'libllama.so.0.8.0')
def parse_meta(line):
    values=list(map(int,line.split(' meta ')[1].split()))
    assert len(values)==17
    retain,owner,generation,loans,invalidations,allocations,limit,tensors,*slots=values
    return dict(retain=bool(retain),owner=owner,generation=generation,loans=loans,invalidations=invalidations,
                allocations=allocations,limit=limit,tensors=tensors,
                slots=[dict(before_capacity=slots[i],size=slots[i+1],capacity=slots[i+2]) for i in (0,3,6)])
@contextlib.contextmanager
def engine(label,cap=1,*,cancel=False,trace=False,memory=False):
    require_time(125)
    run=ROOT/'runs'/(label+'-'+format(time.monotonic_ns(),'x'))
    pilot.private(run)
    # Only this disposable socket can see these controls.
    switch=run/'boundary-on';switch.write_bytes(b'1\n');switch.chmod(0o444)
    ws=ROOT
    store=ROOT/f'images-cap{cap}-{load(PHYSICAL / "BUILD.json")["library_sha256"][:10]}'
    obs=load(ROOT/'OBSERVERS.json')['providers']
    if cap==4:plugins=[ROOT/'shadow.so']+([ROOT/'abort-once.so'] if cancel else [])
    elif trace:plugins=[ROOT/'trace-hooks.so']
    else:plugins=[]
    capdir=run/'capture'
    if trace or memory:pilot.private(capdir)
    if memory:(capdir/'start').touch()
    original=pilot.prefill.cfg_for
    def config(threshold):
        c=original(threshold)
        env=c['environment']
        assert 'LD_PRELOAD' not in env and 'CUDA_INJECTION64_PATH' not in env
        env['X9_PAIR_LAB']=str(run)
        env['X9_PAIR_NEXT_CONTROL']=str(switch)
        if plugins:env['LD_PRELOAD']=':'.join(str(f) for f in plugins)
        if cancel:env['X9_PAIR_ABORT_LAB']=str(run)
        if trace or memory:
            env.update(X9_TRACE_DIR=str(capdir),CUDA_INJECTION64_PATH=str(ROOT/'activity.so'))
            if memory:env['X9_PAIR_MEMORY']='1'
            if trace:env['X9_PAIR_FALLBACK_LOG']=str(run/'fallback.tsv')
        return c
    with patch.object(pilot.prefill,'cfg_for',config), pilot.engine(ws,store,run,geometry=G) as binding:
        ready=load(run/'READY.json');pid=ready['pid'];n=Native(binding)
        expected=load(OLD/'evidence/next/ready.json')['identity']['arithmetic_libraries'].copy()
        expected['libllama.so.0.8.0']=load(PHYSICAL/'BUILD.json')['library_sha256']
        assert n.compat!=load(PRE/'evidence/quality-pass.json')['anchor']['compat']
        assert ready['identity']['arithmetic_libraries']==expected
        assert n.geometry==G.describe() and ready['identity']['offload_thresholds']==[128,128]
        assert ready['only_unix_socket'] and ready['identity']['threads']==[24,24]
        libs={str(f.resolve()):obs[f.name] for f in plugins}
        if trace or memory:libs[str((ROOT/'activity.so').resolve())]=obs['activity.so']
        if libs:pilot.prefill.verify_backing(pid,libs)
        mapped=(Path(f'/proc/{pid}/maps')).read_text()
        if not (trace or memory or plugins):assert not any(str((ROOT/v).resolve()) in mapped for v in obs)
        status=proc_memory(pid)
        leader_mask=sorted(os.sched_getaffinity(pid))
        thread_masks={}
        for thread in Path(f'/proc/{pid}/task').iterdir():
            try:
                mask=','.join(map(str,sorted(os.sched_getaffinity(int(thread.name)))))
                thread_masks[mask]=thread_masks.get(mask,0)+1
            except (FileNotFoundError,ProcessLookupError):
                continue
        assert leader_mask and thread_masks
        # The engine pins the leader and workers individually after numactl launches them.
        # Check the configured CPU set on the actual invocation, record the observed per-thread masks.
        cfg=load(run/'server-config.json');cmd=cfg['command']
        assert '--physcpubind=0-23' in cmd and '--interleave=0,1' in cmd
        for flag in ('-t','-tb'):assert cmd[cmd.index(flag)+1]=='24'
        for flag in ('--cpu-mask','--cpu-mask-batch'):assert cmd[cmd.index(flag)+1]=='0xffffff'
        # Per-area Linux policies, not a global bandwidth or allocation estimate.
        policies={}
        for line in Path(f'/proc/{pid}/numa_maps').read_text().splitlines():
            tok=line.split()
            if len(tok)>1:policies[tok[1]]=policies.get(tok[1],0)+1
        ready.update(phase=label,mode_switch_value=switch.read_text().strip(),extra_libraries=libs,
                     strict_id=n.compat,output_cap=cap,process_status=status,leader_allowed_cpus=leader_mask,thread_affinity_counts=thread_masks,area_policy_counts=policies,
                     trace_requested=trace,allocation_trace=memory,quality_cancel_observer=cancel)
        if cap==4:
            assert (run/'quality-cap.log').read_text().splitlines()[-1].split()[-2:]==['4','4']
        save(E/(run.name+'-ready.json'),ready)
        yield n,run

def anchor(n,run,mode='A',ids=None):
    ids=prefix if ids is None else ids
    previous.put_control(run,mode,-1,False)
    n.erase()
    start=time.monotonic_ns();consumed=n.replay(pack(ids),False);evaluated=time.monotonic_ns()
    assert consumed==len(ids)
    point=previous.canonical(n,ids);end=time.monotonic_ns()
    point.update(ids_sha256=as_ids_hash(ids),output_cap=load(E/(run.name+'-ready.json'))['output_cap'],evaluated=consumed,
                 process_epoch=n.epoch,created_ns=start,prefilled_ns=evaluated,saved_ns=end)
    assert point['compat']==n.compat
    return point

def run_case(n,run,name,mode,ids,point,*,cache=None,at=P,diagnostic=False,count=1,stops=None,pair=False,measure=False):
    require_time(36)
    cap=load(E/(run.name+'-ready.json'))['output_cap']
    if point is not None:
        cache=point['position']
        assert point['compat']==n.compat and point['output_cap']==cap and as_ids_hash(ids[:cache])==point['ids_sha256']
        image=n.images/(point['sha']+'.slot')
        assert image.stat().st_size==point['size']
    assert cache is not None and (run/'boundary-on').read_bytes()==b'1\n'
    fallback=run/'fallback.tsv'
    size=fallback.stat().st_size if fallback.exists() else 0
    actual='A' if mode=='A' else 'U'
    detail=run/'meta-sections.log'
    cursor=detail.stat().st_size if detail.exists() else 0
    def selected(where,selected_mode,first,diag):
        assert where==run and selected_mode==actual
        write_policy(run,mode,first,diag,measure)
    with patch.object(previous,'put_control',selected):
        folder=previous.request(n,run,name,actual,ids,cache,point,diag=diagnostic,count=count,stop=stops,
                                expected_pair=pair,pair_at=at)
    if measure and detail.is_file():
        with detail.open('rb') as f:
            f.seek(cursor);(folder/'meta-sections.log').write_bytes(f.read())
    if fallback.exists():
        with fallback.open('rb') as f:
            f.seek(size);raw=f.read()
        (folder/'fallback.tsv').write_bytes(raw)
        if raw:raise RuntimeError('unexpected whole expert transfer; retained the request and fallback report')
    q=load(folder/'request.json')
    assert q['prompt_sha256']==as_ids_hash(ids) and q['suffix_sha256']==as_ids_hash(ids[cache:])
    comps=[]
    if (folder/'native.log').exists():
        comps=[s.split() for s in (folder/'native.log').read_text().splitlines() if s.startswith('complete ')]
    if pair:
        assert len(comps)==1 and comps[0][1:3]==[actual,str(at)]
        line=next(v for v in (folder/'native.log').read_text().splitlines() if v.startswith('complete '))
        meta=parse_meta(line)
        assert meta['retain']==(mode=='R') and meta['limit']>0 and meta['tensors']>0
        q['meta']=meta
        save(folder/'meta.json',meta)
    else:assert not comps
    q.update(arm=mode,meta_detail=measure)
    save(folder/'request.json',q)
    return folder

def capture_point(n,run,folder,ids,pos,label):
    row=load(folder/'request.json')['captures']
    assert len(row)==1 and row[0]['position']==row[0]['event']['position']==pos
    point=row[0].copy()
    source=n.images/(point['sha']+'.slot')
    # Keep a different backing file for each observed write during this study.
    copies=ROOT/'private-captured-images';copies.mkdir(mode=0o700,exist_ok=True)
    target=copies/(run.name+'-'+label+'.slot')
    with source.open('rb') as first,target.open('xb') as second:shutil.copyfileobj(first,second)
    check=check_image_file(target,point['sha'],point['size'],tokens=pack(ids[:pos]),limit=n.limit)
    assert check['status']=='verified'
    point.update(ids_sha256=as_ids_hash(ids[:pos]),output_cap=4,local_copy=target.name,file_check=check)
    return point
