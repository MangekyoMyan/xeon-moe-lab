"""Guarded synthetic x9ram RAM-retention test. The final named full state stays in host RAM."""
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import time

R=Path(__file__).resolve().parent
F=R/"checkout/current/experiments/state-branches"
sys.path.insert(0,str(F))
from branchctl import rpc
from native import Native,pack,digest
from resident import offline_status
from x9ram_pilot import engine,manager,window,private
from slot_geometry import SlotGeometry

OLD=R.parent/"checkpoint-v2-20261128"
def load(p):return json.loads(Path(p).read_bytes())
def put(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+"\n")
def cmd(root,op,**kw):return rpc(root,dict(op=op,ticket=rpc(root,{"op":"ticket"})["ticket"],**kw))
def seed():
    root=R/'user-store'
    root.mkdir(mode=0o700,exist_ok=False)
    (root/'images').mkdir(mode=0o700)
    src=sqlite3.connect('file:'+str(OLD/'long-evidence/fixed-seed/branches.sqlite3')+'?mode=ro&immutable=1',uri=True)
    dest=sqlite3.connect(root/'branches.sqlite3')
    src.backup(dest)
    for sha,size in src.execute('SELECT sha,bytes FROM blobs WHERE resident=1'):
        orig=OLD/'long-store/images'/(sha+'.slot')
        assert orig.stat().st_size==size
        os.link(orig,root/'images'/orig.name)
    src.close();dest.close()
def trace(run,phase):
    (run/"trace/phase").write_text(phase+"\n")
def snapshot(run,phase):
    p=load(run/'READY.json')['pid']
    status={}
    for l in (Path('/proc')/str(p)/'status').read_text().splitlines():
        k=l.split(':',1)[0]
        if k in ('VmRSS','RssAnon','RssFile','VmLck','VmHWM'):status[k]=int(l.split()[1])*1024
    mem={l.split(':',1)[0]:int(l.split()[1])*1024 for l in Path('/proc/meminfo').read_text().splitlines()
         if l.split(':',1)[0] in ('MemAvailable','Cached','Shmem','SwapTotal')}
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.free,memory.total,power.limit,ecc.mode.current',
                                '--format=csv,noheader,nounits'],text=True).strip()
    return dict(phase=phase,pid=p,proc_bytes=status,linux_bytes=mem,gpu_mib_and_watts=gpu)
def fork_turn(root,run,name,msg):
    cmd(root,'fork',name=name,**{'from':'seed'})
    moved=cmd(root,'checkout',name=name)
    assert moved['exact_head'] and moved['processed']==3501 and moved['replayed']==0,moved
    trace(run,name)
    try:answer=cmd(root,'turn',messages=msg,max_tokens=4)
    finally:trace(run,'idle')
    assert answer['timings']['cache_n']==3501 and answer['timings']['prompt_n']==answer['normalized_input_count']-3501,answer['timings']
    cmd(root,'checkout',name='main')
    return dict(placement=moved,answer=answer)
def worker(action,run,binding):
    root=R/'user-store';n=Native(binding)
    db=sqlite3.connect('file:'+str(root/'branches.sqlite3')+'?mode=ro',uri=True)
    tokens,msgs=db.execute("SELECT tokens,messages FROM snapshots WHERE id=(SELECT sid FROM marks WHERE name='seed')").fetchone();db.close()
    msg=json.loads(msgs)+[{'role':'user','content':'確認できたら英語で OK とだけ答えてください。'}]
    ids=n.render(msg)
    assert pack(ids).startswith(tokens),(len(tokens)//4,len(ids))
    if action=='control':
        assert not rpc(root,{'op':'ram-status'})['marks']
        result=fork_turn(root,run,'disk-control',msg)
        assert result['placement']['restore_tier']=='disk'
        kept=cmd(root,'ram-keep',name='seed')
        assert kept['ram']['bytes']==63788604 and kept['ram']['copied_bytes']==63788604
        result.update(keep=kept,ids=ids,epoch=n.epoch,ram=rpc(root,{'op':'ram-status','verify':True}))
    else:
        point=load(OLD/'long-evidence/anchor.json')['mark']['snapshot'];sha=point['image_sha256']
        assert not (root/'images'/(sha+'.slot')).exists()
        place=cmd(root,'recover')
        assert place['restore_tier']=='host_ram' and place['replayed']==0 and place['from_snapshot']==point['id'],place
        result=fork_turn(root,run,'ram-return',msg)
        assert result['placement']['restore_tier']=='host_ram'
        result.update(recovery=place,ids=ids,epoch=n.epoch,ram=rpc(root,{'op':'ram-status','verify':True}),disk_temporarily_absent=True)
    put(R/'evidence'/('retention-'+action+'.json'),result)
def hardware():
    root=R/'user-store';stage=[]
    sha=load(OLD/'long-evidence/anchor.json')['mark']['snapshot']['image_sha256']
    disk=root/'images'/(sha+'.slot');held=disk.with_name('.held-'+disk.name)
    owner=R.stat()
    run_names={kind:R/'runs'/('r'+kind[0]+str(int(time.time()))) for kind in ('control','return')}
    assert all(len(os.fsencode(path/'native.sock'))<107 and not path.exists() for path in run_names.values())
    with window(R,'RAM-RETENTION'):
        for action in ('control','return'):
            run=run_names[action]
            if action=='return':
                stage.append(dict(after_first_backend_exit=offline_status(root,True)))
                assert disk.is_file() and not held.exists()
                os.rename(disk,held)
            try:
                with engine(R,root,run,observed=True) as binding:
                    private(run/'trace/phase',False)
                    stage.append(snapshot(run,'ready-'+action))
                    with manager(root,binding,run/'manager.log',checkpoint_mode='off'):
                        subprocess.run([sys.executable,'-B',__file__,action,str(run),str(binding)],
                                       user=owner.st_uid,group=owner.st_gid,extra_groups=[],check=True)
                    stage.append(snapshot(run,'finished-'+action))
            finally:
                if action=='return' and held.exists():os.replace(held,disk)
    stage.append(dict(after_normal_api_restored=offline_status(root,True)))
    put(R/'evidence/retention-phases.json',stage)
if __name__=='__main__':
    if sys.argv[1:] == ['seed']:seed()
    elif len(sys.argv)==4:worker(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]))
    else:hardware()
