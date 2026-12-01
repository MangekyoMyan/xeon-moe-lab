"""Guarded one-layer full-model integration in a new short slot, never using the long-context catalog."""
from constants import *
import array, contextlib, math, os, random, shutil, signal, subprocess, time
from unittest.mock import patch
from native import Native, pack, check_image_file
from slot_geometry import SlotGeometry
import pilot_pair as pilot
from planner import Profile, Config, plan
from prefix_io import boundaries, read_image

G=SlotGeometry(1048576,128,True)
P0=639
fixture=j(LAB/'prefill-trace-20261201/evidence/input-control.json')['suffix']
prefix=[0]+fixture[:P0-1]
tail=fixture[395:395+512]
variant=tail[:128]+fixture[37:165]+tail[256:]
assert len(prefix)==639 and len(tail)==len(variant)==512
def rem():return j(R/'deadline.json')['monotonic_end']-time.monotonic()
def put_control(run,mode='A',first=-1,diagnostic=False):
    temp=run/'control.tmp'
    temp.write_text(f'{mode} {first} {int(diagnostic)}\n')
    temp.replace(run/'control')
def trial_rows(folder,other,keys):
    comparisons={}
    for key in keys:
        a=(folder/key).read_bytes(); b=(other/key).read_bytes()
        if key.endswith('.ids'):
            assert len(a)==len(b)==6*128*4
            comparisons[key]={'different':sum(x!=y for x,y in zip(memoryview(a).cast('i'),memoryview(b).cast('i')))}
        else:
            x=memoryview(a).cast('f');y=memoryview(b).cast('f')
            assert len(x)==len(y) and len(x)==(655360 if key.startswith('layer7') else 129280)
            nonfinite=sum(not(math.isfinite(i) and math.isfinite(k)) for i,k in zip(x,y))
            changed=sum(i!=k for i,k in zip(memoryview(a).cast('I'),memoryview(b).cast('I')))
            comparisons[key]=dict(values=len(x),nonfinite=nonfinite,different=changed,
                max_abs=0.0 if not changed else max(abs(i-k) for i,k in zip(x,y) if math.isfinite(i) and math.isfinite(k)),
                first_word=next((s for s,(i,k) in enumerate(zip(memoryview(a).cast('I'),memoryview(b).cast('I'))) if i!=k),None))
    return comparisons
def check(label,folder,other,keys):
    result=trial_rows(folder,other,keys)
    put(folder/(label+'.json'),result)
    assert all(v['different']==0 and not v.get('nonfinite') for v in result.values()),(label,{k:v for k,v in result.items() if v['different'] or v.get('nonfinite')})
def canonical(n,ids):
    tmp,sha,size=n.save(pack(ids)); dest=n.images/(sha+'.slot');os.replace(tmp,dest)
    assert check_image_file(dest,sha,size,tokens=pack(ids),limit=n.limit)['status']=='verified'
    return dict(sha=sha,size=size,compat=n.compat,position=len(ids))
def restore(n,point,ids):
    assert point['compat']==n.compat and point['position']==len(ids)
    receipt=n.restore(point['sha'],pack(ids),point['size'])
    assert receipt['n_restored']==len(ids) and receipt['n_read']==point['size']
    return receipt
def ready_prefix(n,run,mode):
    put_control(run,mode)
    n.erase()
    assert n.replay(pack(prefix),False)==P0
    return canonical(n,prefix)
def evidence_dir(run,name):
    p=E/'trials'/run.name/name;p.mkdir(parents=True,exist_ok=False);return p
def request(n,run,name,mode,ids,cache,point=None,diag=False,count=2,stop=None,expected_pair=None,pair_at=P0):
    target=evidence_dir(run,name)
    prior=restore(n,point,ids[:cache]) if point else None
    put_control(run,mode,pair_at,diag)
    for p in [*run.glob('row-*.f32'),*run.glob('layer7-*.f32'),*run.glob('layer7-*.ids'),*run.glob('graph-proof.tsv')]:p.unlink()
    logs={f:(run/f).stat().st_size if (run/f).exists() else 0 for f in ('native.log','shadow.log')}
    captures=[]
    stops=sorted(set(stop if isinstance(stop,list) else ([] if stop is None else [stop])))
    def receive(event,conn,stream):
        position=event['position']
        assert position in stops and event['bytes']>0
        tmp=n.images/('incoming-'+str(time.time_ns())+'.slot')
        conn.sendall(b'w');read_image(stream,tmp,event['bytes'])
        h=hashfile(tmp); size=tmp.stat().st_size
        assert check_image_file(tmp,h,size,tokens=pack(ids[:position]),limit=n.limit)['status']=='verified'
        os.replace(tmp,n.images/(h+'.slot'));conn.sendall(b'k')
        captures.append(dict(event=event,sha=h,size=size,compat=n.compat,position=position))
    ctx=boundaries(n,stops,stops,receive,diagnostic_logits=True) if stops else contextlib.nullcontext()
    start=time.monotonic_ns()
    try:
        with ctx:res=n.generate(ids,count,lambda _:None)
    finally:
        end=time.monotonic_ns()
        for f,offset in logs.items():
            if (run/f).exists():
                with (run/f).open('rb') as stream:
                    stream.seek(offset);(target/f).write_bytes(stream.read())
        for p in [*run.glob('row-*.f32'),*run.glob('layer7-*.f32'),*run.glob('layer7-*.ids'),*run.glob('graph-proof.tsv')]:
            shutil.copyfile(p,target/p.name)
    result=dict(mode=mode,first=pair_at,len=len(ids),prompt_sha256=hashlib.sha256(pack(ids)).hexdigest(),
        suffix_sha256=hashlib.sha256(pack(ids[cache:])).hexdigest(),restore=prior,request_ns=start,return_ns=end,reply=res,captures=captures)
    put(target/'request.json',result)
    assert res['timings']['cache_n']==cache and res['timings']['prompt_n']==len(ids)-cache
    assert res['sampled_count']==count
    hits=(target/'native.log').read_text().splitlines() if (target/'native.log').exists() else []
    if expected_pair is None:expected_pair=mode in ('S','U') and cache==P0 and len(ids)>=P0+256
    assert sum(x.startswith('complete ') for x in hits)==int(expected_pair),(name,hits,'no/wrong pair')
    assert [v['position'] for v in captures]==stops
    print(run.name,name,round(res['timings']['prompt_ms'],2),res['sampled'],len(hits),flush=True)
    return target
def row_keys():
    return [f'row-{p}.f32' for p in (P0+127,P0+128,P0+255,P0+256)]
def layers():
    return [f'layer7-{p}.{s}' for p in (P0,P0+128) for s in ('f32','ids')]
@contextlib.contextmanager
def service(label,base=False,observer=True,abort_probe=False):
    run=R/'runs'/(label+'-'+str(time.time_ns()))
    pilot.private(run)
    ws=R/'stock' if base else R
    store=R/('scratch-stock' if base else 'scratch-candidate')
    orig=pilot.prefill.cfg_for
    def cfg(t):
        c=orig(t)
        c['environment']['X9_PAIR_LAB']=str(run)
        if observer:c['environment']['LD_PRELOAD']=str(R/'shadow.so')
        if abort_probe:
            assert observer and not base
            c['environment']['LD_PRELOAD']+=':'+str(R/'abort-once.so')
            c['environment']['X9_PAIR_ABORT_LAB']=str(run)
        return c
    with patch.object(pilot.prefill,'cfg_for',cfg),pilot.engine(ws,store,run,geometry=G) as binding:
        ready=j(run/'READY.json'); put(E/(run.name+'-ready.json'),ready)
        if observer:pilot.prefill.verify_backing(ready['pid'],{str(R/'shadow.so'):hashfile(R/'shadow.so')})
        if abort_probe:pilot.prefill.verify_backing(ready['pid'],{str(R/'abort-once.so'):hashfile(R/'abort-once.so')})
        yield Native(binding),run

def quality():
    priorfile=E/'quality-stock.json'
    if not priorfile.exists():
        with service('stock',True) as (n,run):
            point=ready_prefix(n,run,'A')
            prior=request(n,run,'stock','A',prefix+tail[:256],P0,point,True)
            put(priorfile,{'reference':str(prior.relative_to(R)),'point':point})
    prior=R/j(priorfile)['reference']
    with service('quality') as (n,run):
        previous=sorted((E/'trials').glob('quality-*/A-resume-live/request.json'))
        reference={}
        if previous:
            old=previous[-1].parent.parent
            reference={'q1':old/'A-q1','q2':old/'A-q2','fixed':old/'A-fixed','suffix':old/'A-resume-live'}
        for mode in (['S','U','A'] if previous else ['A','S','U']):
            point=ready_prefix(n,run,mode)
            a=request(n,run,mode+'-q1',mode,prefix+tail[:256],P0,point,True)
            if mode=='A':
                reference['q1']=a
                check('stock-off',a,prior,row_keys())
                b=request(n,run,'A-repeat','A',prefix+tail[:256],P0,point,True)
                check('repeat',b,a,row_keys()+layers())
            else:
                check('against-A',a,reference['q1'],row_keys()+layers())
            b=request(n,run,mode+'-q2',mode,prefix+variant[:256],P0,point,True)
            check('future-independent',b,a,[row_keys()[0],*layers()[:2]])
            if mode=='A':reference['q2']=b
            else:check('against-A',b,reference['q2'],row_keys()+layers())
            policy=plan(Config('fixed',1024),'private-synthetic',P0,P0+512,{},8*1024**3,Profile(n.compat),common=P0)
            assert policy['next_position']==1024
            q=request(n,run,mode+'-fixed',mode,prefix+tail,P0,point,True,stop=1024)
            put(q/'planner.json',policy)
            checkpt=j(q/'request.json')['captures'][0]
            rr=request(n,run,mode+'-resume-live',mode,(prefix+tail)[:1024]+fixture[720:727],1024,checkpt,True)
            if mode=='A': reference['fixed']=q;reference['suffix']=rr
            else:
                keys=[p.name for p in reference['fixed'].glob('row-*.f32')]
                check('against-A',q,reference['fixed'],keys)
                check('against-A',rr,reference['suffix'],[p.name for p in reference['suffix'].glob('row-*.f32')])
            if mode=='U':
                put(E/'restore-check.json',dict(point=checkpt,reference=str(rr.relative_to(R)),initial_epoch=n.epoch))
        # A copied as numeric evidence may come from a previous candidate-off binary.
        # Recheck the current build's A against every current S/U before starting the timing stage.
        folder=E/'trials'/run.name
        for m in ('S','U'):
            for task in ('q1','q2','fixed','resume-live'):
                a=folder/('A-'+task); other=folder/(m+'-'+task)
                keys=[f.name for f in a.glob('row-*.f32')]
                if task in ('q1','q2','fixed'):keys+=layers()
                check('current-A',other,a,keys)
    with service('restore') as (n,run):
        receipt=j(E/'restore-check.json')
        assert receipt['initial_epoch']!=n.epoch
        r=request(n,run,'fresh-U','U',(prefix+tail)[:1024]+fixture[720:727],1024,receipt['point'],True)
        ref=R/receipt['reference'];check('fresh',r,ref,[p.name for p in ref.glob('row-*.f32')])
    put(E/'quality-complete.json',{'passed':True})
def timing():
    import itertools
    orders=list(itertools.permutations('ASU'))
    random.Random(1201).shuffle(orders)
    put(E/'timing-order.json',orders)
    with service('timing',observer=False) as (n,run):
        points={m:ready_prefix(n,run,m) for m in 'ASU'}
        for mode in 'ASU':request(n,run,'warm-'+mode,mode,prefix+tail[:256],P0,points[mode],count=1)
        for i,row in enumerate(orders):
            for mode in row:request(n,run,f'b{i}-{mode}',mode,prefix+tail[:256],P0,points[mode],count=1)
    put(E/'timing-complete.json',{'passed':True})
def run(stage):
    assert os.geteuid()==0 and __debug__ and j(R/'BEFORE.json')['API_health']=='ok'
    assert j(E/'before-pins.json')['resident_file_bytes']==801099760
    if not (R/'deadline.json').exists():
        put(R/'deadline.json',dict(monotonic_start=time.monotonic(),monotonic_end=time.monotonic()+3600,unix_start=time.time(),unix_end=time.time()+3600))
    assert rem()>480,'one hour from first maintenance entry'
    def expire(*_):raise TimeoutError('reserve for ordinary API restoration')
    signal.signal(signal.SIGALRM,expire)
    with pilot.window(R,'PAIR-INTEGRATION-'+stage):
        signal.setitimer(signal.ITIMER_REAL,rem()-300)
        try:
            if stage=='experiment':
                if not (E/'quality-complete.json').exists():quality()
                if rem()>950 and not (E/'timing-complete.json').exists():timing()
            elif stage=='followup':
                import trace_pair, boundary_cases
                trace_pair.run()
                if rem()>850:
                    boundary_cases.run_extra()
            elif stage=='boundaries':
                import boundary_cases
                boundary_cases.run_extra()
            elif stage=='trace':
                import trace_pair
                trace_pair.run()
            else:raise ValueError(stage)
        finally:signal.setitimer(signal.ITIMER_REAL,0)
if __name__=='__main__':run(sys.argv[1])
