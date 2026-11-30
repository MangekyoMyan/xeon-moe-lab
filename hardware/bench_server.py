"""Study-only manager. All component controls execute in the same thread as normal recover."""
import contextlib
import hashlib
import resource
from scratch import *
from stream_sha_candidate import CHUNK,Gcrypt
import branchctl
import native
from manager import Manager
from native import check_image_file

original=Manager.handle
buffers={}
candidate=None

def counters():
    r=resource.getrusage(resource.RUSAGE_SELF)
    return dict(wall_ns=time.monotonic_ns(),unix_ns=time.time_ns(),cpu_ns=time.process_time_ns(),thread_ns=time.thread_time_ns(),
                minor=r.ru_minflt,major=r.ru_majflt,rss_hi_kib=r.ru_maxrss,io=io(os.getpid()))
def environment():
    status=Path('/proc/self/status').read_text().splitlines()
    return dict(pid=os.getpid(),affinity=sorted(os.sched_getaffinity(0)),nice=os.getpriority(os.PRIO_PROCESS,0),
                cgroup=Path('/proc/self/cgroup').read_text().strip(),uid=os.getuid(),gid=os.getgid(),
                allowed=[v for v in status if v.startswith(('Cpus_allowed_list','Mems_allowed_list','VmRSS'))],
                numa_policy=Path('/proc/self/numa_maps').read_text().splitlines()[0].split()[1],
                python=sys.version,hash_module=hashlib.sha256().__class__.__module__,buffer=CHUNK)
def rss():
    return int(next(v.split()[1] for v in Path('/proc/self/status').read_text().splitlines() if v.startswith('VmRSS:')))*1024
def control(manager,req,emit=lambda _text:None):
    global candidate
    op=req['op']
    if manager.store.root!=SCRATCH:
        raise RuntimeError("diagnostics restricted to the independent catalog")
    if op=='trial-env':return environment()
    if op=='trial-free':
        sizes=[len(x) for x in buffers.values()]
        buffers.clear()
        return dict(freed=sizes,rss=rss())
    if op=='trial-qa':
        p=manager.store.snap(manager.store.branch()['head'])
        goal=len(p['tokens'])//4
        msgs=follow_messages(json.loads(p['messages']));ids=manager.native.render(msgs)
        assert pack(ids).startswith(p['tokens']) and len(ids)-goal==22
        run=manager.native.socket.parent;tag='qa-'+str(goal)+'-'+req['implementation']
        assert req['implementation'] in ('stock','candidate')
        phase(run,tag)
        try:v=manager.native.generate(ids,4,lambda _t:None)
        finally:phase(run,'idle')
        assert v['timings']['cache_n']==goal and v['timings']['prompt_n']==22
        return dict(tag=tag,input_ids=ids[goal:],result=v)
    if op not in ('trial-component','trial-prepare') and not (op=='recover' and 'trial_backend' in req):
        if op=='recover' and not (E/"bench-initial.json").exists():
            t=counters();r=original(manager,req,emit)
            put(E/"bench-initial.json",dict(start=t,end=counters(),result=r))
            return r
        return original(manager,req,emit)
    p=manager.store.snap(manager.store.branch()['head'])
    length=len(p['tokens'])//4
    assert length in SIZES and length==req['length']
    path=manager.store.ram.path(p['sha']);st=path.stat()
    def location():
        return dict(sha=p['sha'],bytes=p['bytes'],path=str(path),ino=st.st_ino,dev=st.st_dev,position=length)
    if op=='trial-prepare':
        assert meminfo()['MemAvailable']-p['bytes']>=64*1024**3
        pre=counters();prior=rss();data=path.read_bytes();after=counters()
        assert len(data)==p['bytes'] and hashlib.sha256(data).hexdigest()==p['sha']
        verified_end=counters()
        buffers[length]=memoryview(data)
        return dict(source=location(),start=pre,end=after,verified_end=verified_end,
                    rss_before=prior,rss_after=rss(),resident=resident_pages(path))
    if op=='recover':
        version=req['trial_backend'];assert version in ('stock','candidate')
        if version=='candidate' and candidate is None:candidate=Gcrypt()
        original_module=native.hashlib
        if version=='candidate':native.hashlib=candidate
        try:
            pre=counters();result=original(manager,req,emit);post=counters()
        finally:native.hashlib=original_module
        actual=(manager.native.images/result['native_restore_receipt']['filename']).stat()
        assert os.path.samestat(actual,st)
        result['diag']=dict(start=pre,end=post,source=location(),implementation=version)
        return result
    mode=req['component'];phases={}
    if mode=='F':
        phases=dict(sha_ms=0.,token_ids_ms=0.)
        pre=counters()
        verified=check_image_file(path,p['sha'],p['bytes'],tokens=p['tokens'],limit=manager.native.limit,times=phases)
        post=counters()
        assert verified['status']=='verified'
        size=p['bytes']
    elif mode=='H':
        view=buffers[length];size=len(view)
        pre=counters();h=hashlib.sha256()
        for i in range(0,size,CHUNK):
            h.update(view[i:i+CHUNK])
        assert h.hexdigest()==p['sha'];post=counters()
    elif mode=='R':
        with os.fdopen(os.open(path,os.O_RDONLY|os.O_NOFOLLOW),'rb') as stream:
            assert os.path.samestat(os.fstat(stream.fileno()),st)
            pre=counters();buf=bytearray(CHUNK);size=0
            while (n:=stream.readinto(buf)):size+=n
            post=counters()
        assert size==p['bytes']
    else:raise ValueError(mode)
    return dict(component=mode,source=location(),bytes_processed=size,start=pre,end=post,phase_ms=phases)

if __name__=='__main__':
    Manager.handle=control
    # Default serve() performs the initial recovery before accepting clients.
    branchctl.cli()
