from paths import *
import os, resource, statistics, time
def policy():
    resource.setrlimit(resource.RLIMIT_DATA,(700*1024**2,700*1024**2))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    os.nice(8)
def main():
    cfg=read(PREV/'BEFORE.json');files=cfg['mapped_gguf_files']
    env={'PATH':'/usr/bin:/bin','LANG':'C','LD_LIBRARY_PATH':':'.join(old_dirs()),'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
    with (E/'cpu-inventory.stderr').open('wb') as err:
        v=subprocess.check_output(['/usr/bin/taskset','-c','0',str(ROOT/'cpu-probe'),'inventory',files[0]],env=env,preexec_fn=policy,stderr=err,timeout=60,text=True).split()
    nt,devices,no_payload=map(int,v);assert nt>0 and no_payload and not devices
    limit=max(128*40,32*nt)
    raw={};all_rows=[];order=['fresh','reset','reset','fresh','reset','fresh','fresh','reset']
    for batch,mode in enumerate(order):
        cmd=['/usr/bin/taskset','-c','0',str(ROOT/'cpu-probe'),mode,str(limit),'12']
        s=time.monotonic_ns();out=subprocess.check_output(cmd,env=env,preexec_fn=policy,timeout=30);end=time.monotonic_ns()
        rows=[]
        for line in out.decode().splitlines():
            k,i,op,wall,cpu,mi,ma,sz,cap,n=line.split()
            rows.append(dict(rep=int(k),slot=int(i),op=op,wall_ns=int(wall),cpu_ns=int(cpu),minor=int(mi),major=int(ma),bytes=int(sz),capacity=int(cap),nodes=int(n)))
        assert all(r['nodes']==limit*(2 if r['slot']==2 else 1) for r in rows)
        assert sum(r['op']!='destroy' for r in rows)==36
        raw[str(batch)]=dict(mode=mode,start_ns=s,end_ns=end,rows=rows)
        for k in range(12):
            sel=[r for r in rows if r['rep']==k and r['op']!='destroy'];assert len(sel)==3
            all_rows.append(dict(batch=batch,mode=mode,rep=k,**{f:sum(t[f] for t in sel) for f in ('wall_ns','cpu_ns','minor','major','bytes','capacity')}))
    def quant(sel):
        return {k:statistics.median(r[k] for r in sel) for k in ('wall_ns','cpu_ns','minor','major','bytes','capacity')}
    summary={m:{phase:quant([r for r in all_rows if r['mode']==m and (r['rep']==0)==(phase=='cold')]) for phase in ('cold','warm')} for m in ('fresh','reset')}
    save(E/'cpu-screen.json',dict(inventory=dict(loaded_descriptors=nt,devices=devices,weight_payload_allocated=False,ubatch=128,backend_samplers=0,training=False,limit=limit),geometry='ordinary CPU-only ggml graph constructor and empty graph reset, no model evaluation or GPU computation',fixed_cpu=0,interleave='OS default for this CPU screen',separate_process_order=order,raw=raw,summary=summary))
    print(nt,limit,summary)
if __name__=='__main__':main()
