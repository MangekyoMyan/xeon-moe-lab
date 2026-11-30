"""Independent, narrower validation of submissions, stream sync returns and the L7 copy-size sequence."""
import bisect,gzip,hashlib,itertools,json,struct,sys
from collections import defaultdict,Counter
from pathlib import Path
from statistics import median
R=Path(__file__).resolve().parent;E=R/'evidence';ROW=struct.Struct('<8I4Q')
def j(p):return json.loads(p.read_bytes())
def analyze(old):
    e=old/'evidence';header=j(e/'trace-complete.json');t=header['types'];b=j(e/'trace-boundary.json');names=j(e/'api-names.json')['names'];pid=b['pid'];lo=b['lo'];hi=b['hi']
    widths={(v['bytes_per_expert'],v['dims'][2]) for v in j(e/'expert-metadata.json')['rows']};allowed=set()
    for width,n in widths:
        allowed.update(width*i for i in range(1,n+1));allowed.update(width*i+min(width,512) for i in range(1,n))
    cpu=defaultdict(list);sync_all=[];sync_thread=defaultdict(list);gpu=[];codes=Counter();issued=Counter();rawhash=hashlib.sha256();nrow=0
    with gzip.open(e/'activity.bin.gz','rb') as f:
        while piece:=f.read(ROW.size*16384):
            rawhash.update(piece)
            for kind,cb,dev,ctx,s,corr,aa,bb,a,z,val,aux in ROW.iter_unpack(piece):
                nrow+=1
                if not lo<=a<=z<=hi:continue
                if kind in (t['driver'],t['runtime']) and aa==pid:
                    domain='driver' if kind==t['driver'] else 'runtime';fn=names[domain].get(str(cb),'?')
                    if val:codes[fn,val]+=1
                    if fn in ('cudaStreamSynchronize_v3020','cudaMemcpyAsync_v3020','cuLaunchKernel','cudaLaunchKernel_v7000','cudaGraphLaunch_v10000'):
                        if fn.startswith('cudaStreamSync') and val==0:
                            sync_all.append(z);sync_thread[bb].append(z)
                        else:cpu[corr].append((fn,a,z,bb))
                    if fn.startswith('cudaEventCreate') and val==0:issued[fn]+=1
                if kind==t['kernel']:gpu.append((a,z,'kernel',corr,0,0))
                if kind==t['copy'] and cb==1 and val in allowed:gpu.append((a,z,'copy',corr,aa,val))
    assert rawhash.hexdigest()==j(e/'trace-file.json')['sha256'] and nrow==header['rows']
    for tt in sync_thread.values():tt.sort()
    sync_all.sort();gpu.sort()
    grouped=[];seen=Counter();life=defaultdict(list)
    for family,rs in itertools.groupby(gpu,key=lambda v:v[2]):
        stamps=[];seq=[];ends=[]
        for a,z,_,cid,rcid,size in rs:
            candidates={call for i in (cid,rcid) if i for call in cpu.get(i,()) if (call[0]=='cudaMemcpyAsync_v3020')==(family=='copy')}
            assert len(candidates)==1
            call=candidates.pop();assert call[1]<=a<z and call[1]<=call[2]
            stamps.append((call[1],call[3]));ends.append(z);seq.append(size);seen[family]+=1;life[family].append((call[1],z))
        earliest=min(stamps);grouped.append((family,earliest,max(ends),seq))
    totals=Counter();gaps=defaultdict(list);subclock=b['calls'][0]['scheduler_submits'];copies_by_group=[[] for _ in subclock]
    for family,(begin,tid),_,sizes in grouped:
        if family=='copy':
            candidates=[i for i,(a,z) in enumerate(subclock) if a<=begin<=z];assert len(candidates)==1
            copies_by_group[candidates[0]].append(sizes)
    for (fam,_,end,_),(_, (nxt,tid),_,_) in zip(grouped,grouped[1:]):
        gap=nxt-end;gaps[fam].append(gap)
        totals['switches']+=1;totals['positive_gap']+=int(gap>0)
        totals['sync_return_between']+=int(bisect.bisect_right(sync_all,end)<bisect.bisect_left(sync_all,nxt))
        local=sync_thread[tid];totals['next_issuer_thread_sync_between']+=int(bisect.bisect_right(local,end)<bisect.bisect_left(local,nxt))
    layer=j(E/'layer-plan.json');match=[];bytes_total=0
    for i,row in enumerate(layer['groups']):
        grp=copies_by_group[i];assert len(grp)==111
        for k,pr in enumerate(row['projections']):
            signature=[a[1] for a in pr['ranges']];candidates=[n for n,seq in enumerate(grp) if seq==signature]
            match.append(dict(group=i,tensor=pr['tensor'],expected_ordinal=3*7+k,matching_ordinals=candidates,match=grp[3*7+k]==signature))
            if match[-1]['match']:bytes_total+=sum(signature)
    def joined(values):
        result=[]
        for a,b in sorted(values):
            if result and a<=result[-1][1]:result[-1]=(result[-1][0],max(b,result[-1][1]))
            else:result.append((a,b))
        return result
    first=joined(life["kernel"]);second=joined(life["copy"]);i=h=overlap=0
    while i<len(first) and h<len(second):
        a,b=first[i];x,y=second[h];overlap+=max(0,min(b,y)-max(a,x))
        if b<=y:i+=1
        else:h+=1
    return dict(trace_rows=nrow,raw_sha=rawhash.hexdigest(),records=dict(seen),totals=dict(totals),submission_to_GPU_end_overlap_ns=overlap,
        counts=dict(Counter(g[0] for g in grouped)),phase_gap_ns={k:dict(min=min(v),median=median(v),max=max(v)) for k,v in gaps.items()},
        candidate_copy_groups_per_ubatch=list(map(len,copies_by_group)),layer7_size_signatures=match,
        bytes_at_confirmed_ordinals=bytes_total,nonzero_cuda_api_returns=[dict(api=k[0],code=k[1],count=v) for k,v in codes.items()],
        event_creations=dict(issued),syncs=len(sync_all))
if __name__=='__main__':
    old=Path(sys.argv[1]) if len(sys.argv)>1 else (E/'previous-trace' if (E/'previous-trace').is_dir() else R.parent/'prefill-trace-20261201/share')
    d=analyze(old);(E/'submission-check.json').write_text(json.dumps(d,indent=2)+'\n')
    print(d['totals'],len([v for v in d['layer7_size_signatures'] if v['match']]),d['bytes_at_confirmed_ordinals'])
