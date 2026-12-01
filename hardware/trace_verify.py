"""Join CUPTI copy activities to timed ggml uploads, lengths, actual GGUF offsets and graph submissions."""
import bisect, collections, gzip, struct
from constants import *

def run(evidence=None,save=True):
    root=evidence or E
    d=root/'trace'; c=j(d/'complete.json'); info=j(d/'file.json')
    blob=gzip.decompress((d/'activity.bin.gz').read_bytes())
    assert len(blob)==64*c['rows'] and hashlib.sha256(blob).hexdigest()==info['raw_sha256']
    assert not any(c[v] for v in ('errors','overflow','dropped_before','dropped','unexpected'))
    t=c['types']; names=j(root/'api-names.json' if (root/'api-names.json').exists() else PRIOR/'share/evidence/api-names.json')['names']
    runtime=[];launch=[];copies={};kernels=collections.defaultdict(list);allcopies=[];allkernels=[]
    for r in struct.iter_unpack('<8I4Q',blob):
        k,cb,dev,ctx,stream,corr,x,y,a,b,val,z=r
        if k==t['copy']:
            allcopies.append((a,b,cb,val))
            if cb==1:
                for id_ in set((corr,x)):
                    copies.setdefault(id_,[]).append((a,b,stream,val,y,corr,x))
        if k==t['kernel']:
            kernels[corr].append((a,b,stream));allkernels.append((a,b))
        elif k in (t['runtime'],t['driver']) and val==0:
            name=names['runtime' if k==t['runtime'] else 'driver'].get(str(cb),'')
            if k==t['runtime'] and name.startswith('cudaMemcpyAsync_'):runtime.append((a,b,corr))
            if 'LaunchKernel' in name or 'GraphLaunch' in name:launch.append((a,b,corr))
    runtime.sort();launch.sort()
    def inside(index,a,b):
        return [r for r in index[bisect.bisect_left(index,(a,)):bisect.bisect_right(index,(b+1,))] if a<=r[0]<=r[1]<=b]
    meta=j(root/'model-layer.json' if (root/'model-layer.json').exists() else PRIOR/'share/evidence/model-layer.json')
    ups=[];seen=set()
    for line in (d/'uploads.tsv').read_text().splitlines():
        a,b,tid,name,off,count,file,source=line.split();a,b,off,count,source=map(int,(a,b,off,count,source))
        tensor=next(k for k in meta if k in name); md=meta[tensor]
        assert file==md['file'] and source==md['offset']+off
        match=inside(runtime,a,b);assert len(match)==1,match
        events=list(set(copies[match[0][2]]));assert len(events)==1
        ev=events[0];assert ev[3]==count and ev[4]==(2<<16|3) and ev not in seen
        seen.add(ev);ups.append((a,b,tensor,off,count,ev[0],ev[1],ev[2]))
    ops=[]
    for line in (d/'consumers.tsv').read_text().splitlines():
        a,b,tid,rc,*nodes=line.split();a=int(a);b=int(b);assert rc=='0'
        device={r for _,_,c_ in inside(launch,a,b) for r in kernels[c_]}
        assert device
        ops.append((a,b,nodes,min(x[0] for x in device),max(x[1] for x in device),len(device),{x[2] for x in device}))
    result={}
    for mode in 'ASU':
        req=j(root/'trials'/info['run']/mode/'request.json'); a=req['request_ns'];b=req['return_ns']
        chosen=[u for u in ups if a<=u[0]<=u[1]<=b]
        consumers=[v for v in ops if a<=v[0]<=v[1]<=b]
        assert len(chosen)>0 and sum(len(v[2]) for v in consumers)==6
        assert len({r[-1] for r in chosen})==1
        order=sorted([(r[5],'copy',r[2],r[6]) for r in chosen]+[(v[3],'compute',','.join(v[2]),v[4]) for v in consumers])
        # A split may also run shared/other kernels; its GPU interval encloses its recorded GEMM(s).
        assert all(x[3]<=y[0] for x,y in zip(order,order[1:]))
        stages=[s for i,s in enumerate([(k,n) for _,k,n,_ in order]) if not i or s!=(order[i-1][1],order[i-1][2])]
        result[mode]=dict(routed_HtoD=sum(r[4] for r in chosen),routed_copies=len(chosen),
            submitted_ranges=[[r[2],r[3],r[4]] for r in chosen],
            device_streams=sorted({r[-1] for r in chosen}),routed_GPU_copy_ms=sum(r[6]-r[5] for r in chosen)/1e6,
            consumed_sequence=[list(v[2]) for v in consumers],device_timeline_stages=stages,
            all_HtoD=sum(n for s,e,id_,n in allcopies if a<=s<=e<=b and id_==1),
            all_DtoH=sum(n for s,e,id_,n in allcopies if a<=s<=e<=b and id_==2),
            all_gpu_kernels=sum(a<=s<=e<=b for s,e in allkernels))
    assert result['A']['routed_HtoD']==result['S']['routed_HtoD']>result['U']['routed_HtoD']
    if save:put(root/'trace-recomputed.json',result)
    return result
if __name__=='__main__':print({k:(v['routed_HtoD'],v['routed_copies']) for k,v in run().items()})
