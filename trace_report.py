"""Recompute CUDA/host timings and file-backed transfers from this run's records.

Input timings are measured, with no acceptance threshold derived from the old 81 ms observation.
"""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import statistics
import struct

ROW=struct.Struct('<8I4Q')
def j(p):return json.loads(p.read_bytes())
def ms(ns):return ns/1e6
def save(p,data):p.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def lookup(starts,ends,a,b):
    idx=bisect_right(starts,a)-1
    return idx if idx>=0 and b<=ends[idx] else None

def ranges(ids,meta):
    stride=meta['stride'];total=meta['bytes'];assert total==384*stride
    result=[];ids=sorted(set(ids));i=0
    while i<len(ids):
        lo=hi=ids[i];i+=1
        while i<len(ids) and ids[i]==hi+1:hi=ids[i];i+=1
        off=lo*stride;n=min(total,(hi+1)*stride+512)-off
        result.append((off,n))
    return result

def partition(spans,a,b):
    ordered=sorted(spans)
    first=last=ordered[0][0];busy=0
    for lo,hi in ordered:
        assert a<=lo<=hi<=b
        busy+=max(0,hi-max(last,lo));last=max(last,hi)
    v=dict(before_first=first-a,gpu_union=busy,internal_gaps=last-first-busy,after_last=b-last)
    assert sum(v.values())==b-a and min(v.values())>=0
    return {k:ms(vv) for k,vv in v.items()}

def activities(root,e,plan,route0,route1):
    directory=e/'trace';file=j(directory/'file.json');capture=j(directory/'complete.json');types=capture['types']
    raw=gzip.decompress((directory/'activity.bin.gz').read_bytes())
    assert len(raw)==ROW.size*capture['rows'] and hashlib.sha256(raw).hexdigest()==file['raw_sha256']
    assert not any(capture[k] for k in ('overflow','errors','dropped_before','dropped','unexpected'))
    labels=file['labels'];assert labels==plan['trace_order']
    req={k:j(e/file['cases'][k]['case']/'request.json') for k in labels}
    req_lo=[req[k]['request_ns'] for k in labels];req_hi=[req[k]['return_ns'] for k in labels]
    assert all(r<=s for r,s in zip(req_hi,req_lo[1:]))
    assert all(req[k]['reply']['timings']['cache_n']==639 and req[k]['reply']['timings']['prompt_n']==256 for k in labels)
    pid=j(e/(file['run']+'-ready.json'))['pid'];heads=j(e/'expert-headers.json');api=j(e/'api-names.json')['names']
    upload=[];consumer=[];sub=[]
    for line in (directory/'uploads.tsv').read_text().splitlines():
        lo,hi,tid,il,proj,off,size,backing,disk,buf,stage=line.split()
        lo,hi,tid,il,off,size,disk,buf,stage=map(int,(lo,hi,tid,il,off,size,disk,buf,stage))
        md=heads[f'blk.{il}.ffn_{proj}_exps.weight']
        assert md['file']==backing and md['offset']+off==disk and 0<=off<off+size<=md['bytes']
        assert off%md['stride']==0
        upload.append((lo,hi,tid,il,proj,off,size,backing,disk,buf,stage))
    for line in (directory/'consumers.tsv').read_text().splitlines():
        lo,hi,tid,id_,il,p,buf,stage=line.split()
        lo,hi,tid,id_,il,buf,stage=map(int,(lo,hi,tid,id_,il,buf,stage))
        if not sub or sub[-1][:4]!=(lo,hi,tid,id_):sub.append((lo,hi,tid,id_))
        consumer.append((len(sub)-1,il,p,buf,stage))
    ulo=[v[0] for v in upload];uhi=[v[1] for v in upload]
    slo=[v[0] for v in sub];shi=[v[1] for v in sub]
    assert all(a<=b for a,b in zip(uhi,ulo[1:])) and all(a<=b for a,b in zip(shi,slo[1:]))
    names={types[k]:{int(cb):name for cb,name in api[k].items()} for k in ('runtime','driver')}
    memcodes={cb for cb,n in names[types['runtime']].items() if n.startswith('cudaMemcpyAsync_')}
    launches={t:{cb for cb,n in values.items() if 'LaunchKernel' in n or 'GraphLaunch' in n} for t,values in names.items()}
    corr_up={};corr_op={};submissions={}
    for kind,cb,_,_,_,corr,process,tid,a,b,status,_ in ROW.iter_unpack(raw):
        if kind not in names or status!=0:continue
        if lookup(req_lo,req_hi,a,b) is None:continue
        # In this collector API extra1 is PID and extra2 is the Linux TID.
        if kind==types['runtime'] and cb in memcodes:
            idx=lookup(ulo,uhi,a,b)
            if idx is not None:
                assert process==pid and tid==upload[idx][2] and corr not in corr_up
                corr_up[corr]=idx
        if cb in launches[kind]:
            idx=lookup(slo,shi,a,b)
            if idx is not None:
                assert process==pid and tid==sub[idx][2] and corr_op.get(corr,idx)==idx
                corr_op[corr]=idx
        nm=names[kind].get(cb,'')
        if any(s in nm for s in ('Memcpy','Memset','LaunchKernel','GraphLaunch')):
            item=(a,b,nm,tid)
            if corr not in submissions or a<submissions[corr][0]:submissions[corr]=item
    assert set(corr_up.values())==set(range(len(upload))) and len(corr_up)==len(upload)
    copy_events={};kernel_windows=defaultdict(list);spans=defaultdict(list);h2d=defaultdict(list);dirs=defaultdict(Counter)
    first_submit={};first_any={};kernel_count=Counter();kind_stats=defaultdict(Counter)
    tracked={types[k] for k in ('copy','peer','kernel','memset')}
    for kind,cb,dev,ctx,stream,corr,associated,flags,a,b,size,extra in ROW.iter_unpack(raw):
        if kind not in tracked:continue
        idx=lookup(req_lo,req_hi,a,b)
        if idx is None:
            assert not any(a<right and b>left for left,right in zip(req_lo,req_hi));continue
        label=labels[idx];spans[label].append((a,b))
        links={corr,associated} if kind==types['copy'] else {corr}
        hosts=[submissions[k] for k in links if k in submissions]
        if hosts:
            hit=min(hosts)
            if label not in first_submit or hit<first_submit[label]:first_submit[label]=hit
        if label not in first_any or a<first_any[label][0]:
            first_any[label]=(a,b,kind,cb,min(hosts) if hosts else None)
        if kind==types['kernel']:
            kernel_count[label]+=1
            if corr in corr_op:kernel_windows[corr_op[corr]].append((a,b,stream))
        if kind!=types['copy']:continue
        dirs[label][cb]+=size
        if cb!=1:continue
        tagged={corr_up[k] for k in links if k in corr_up};assert len(tagged)<=1
        ui=next(iter(tagged),None)
        if ui is not None:
            u=upload[ui]
            assert ui not in copy_events and dev==0 and (flags&65535)==3 and (flags>>16) in (1,2) and size==u[6] and lookup(req_lo,req_hi,u[0],u[1])==idx
            copy_events[ui]=(a,b,stream)
        h2d[label].append((a,b,size,flags,ui))
        kind_stats[label][(flags>>16,flags&65535)]+=1
    assert len(copy_events)==len(upload) and len(kernel_windows)==len(sub)
    by_op=defaultdict(list); l7_cons=defaultdict(list)
    for oi,il,p,buf,stage in consumer:
        idx=lookup(req_lo,req_hi,slo[oi],shi[oi]);label=labels[idx]
        devops=kernel_windows[oi];assert devops
        entry=(slo[oi],min(x[0] for x in devops),max(x[1] for x in devops),buf,stage,set(x[2] for x in devops))
        by_op[label,il,p].append(entry)
        if il==7:l7_cons[label].append(p)
    by_group=defaultdict(list);exact=defaultdict(dict);target_ranges=defaultdict(list);not_same_dest=Counter()
    order=defaultdict(list)
    placement=defaultdict(list)
    for ui,u in enumerate(upload):
        lo,hi,tid,il,p,off,size,backing,disk,buf,stage=u;idx=lookup(req_lo,req_hi,lo,hi);label=labels[idx];mode=req[label]['mode']
        begin,end,stream=copy_events[ui]
        phases=by_op[label,il,p];assert len(phases)==2
        oi=bisect_left([z[0] for z in phases],hi);assert oi<2
        op=phases[oi];assert op[3]==buf and op[4]==stage and end<=op[1] and stream in op[5]
        if il==7:
            target_ranges[label].append((p,off,size))
            order[label].append((begin,end,'upload',p))
            if mode!='A':assert oi==0 and phases[1][3:5]==op[3:5]
        else:
            key=(il,p,oi,backing,disk,size)
            assert key not in exact[label]
            exact[label][key]=(end-begin,buf,stage)
        by_group[label,il,p,oi].append((off,size))
        placement[label].append(((il,p,oi,backing,disk,size),buf,stage,begin))

    cases={};aux={}
    for label in labels:
        rq=req[label];mode=rq['mode'];groups=(route0,route1)
        projs=('gate','up','down')
        assert all(len(by_op[label,il,p])==2 for il in range(37) for p in projs)
        expect_seq=list(projs)*2 if mode=='A' else [p for p in projs for _ in range(2)]
        assert l7_cons[label]==expect_seq
        if mode=='A': sequence=[(p,g) for g in groups for p in projs]
        elif mode=='S':sequence=[(p,g) for p in projs for g in groups]
        else:sequence=[(p,route0|route1) for p in projs]
        expect=[(p,off,n) for p,ids in sequence for off,n in ranges(ids,heads[f'blk.7.ffn_{p}_exps.weight'])]
        assert target_ranges[label]==expect
        for p in projs:
            for op in by_op[label,7,p]:
                order[label].append((op[1],op[2],'compute',p))
        devorder=sorted(order[label]);assert all(a[1]<=b[0] for a,b in zip(devorder,devorder[1:]))
        allcopies=sorted(h2d[label]);assert all(a[1]<=b[0] for a,b in zip(allcopies,allcopies[1:]))
        sel=[v for v in allcopies if v[-1] is not None and upload[v[-1]][3]==7]
        rem=[v for v in allcopies if v[-1] is None or upload[v[-1]][3]!=7]
        def roll(x):return dict(copies=len(x),bytes=sum(z[2] for z in x),gpu_ns=sum(z[1]-z[0] for z in x))
        sizes=defaultdict(lambda:[0,0])
        for a,b,n,mem,idx in rem:sizes[n][0]+=1;sizes[n][1]+=b-a
        wall=partition(spans[label],rq['request_ns'],rq['return_ns'])
        origin=rq['request_ns'];ev=first_any[label];submitted=first_submit[label]
        cases[label]=dict(mode=mode,wall_ms=ms(rq['return_ns']-origin),wall_parts_ms=wall,native_ms=rq['reply']['timings']['prompt_ms'],
             first_visible_ms=ms(rq['reply']['first_ns']-origin),target=roll(sel),remaining=roll(rem),all_HtoD=roll(allcopies),
             all_DtoH_B=dirs[label][2],kernels=kernel_count[label],tracked_other_weight_copies=len(exact[label]),
             tracked_other_weight_bytes=sum(k[-1] for k in exact[label]),remaining_sizes={str(n):v for n,v in sorted(sizes.items())},
             mem_kinds={f'{a}/{b}':v for (a,b),v in kind_stats[label].items()},
             target_consumer_order=expect_seq,target_streams=sorted(set(copy_events[z[-1]][2] for z in sel)),
             first_correlated_submit=dict(start_ms=ms(submitted[0]-origin),end_ms=ms(submitted[1]-origin),api=submitted[2]),
             first_device=dict(at_ms=ms(ev[0]-origin),kind=ev[2],id=ev[3],host_api=ev[4][2] if ev[4] else None,host_start_ms=ms(ev[4][0]-origin) if ev[4] else None,host_end_ms=ms(ev[4][1]-origin) if ev[4] else None))
        fb=e/file['cases'][label]['case']/'fallback.tsv'
        bank_sizes={h['bytes'] for h in heads.values()}
        cases[label]['untagged_HtoD_of_expert_bank_size']=[{'bytes':n,'gpu_ms':ms(b-a)} for a,b,n,kind,idx in allcopies if idx is None and n in bank_sizes]
        cases[label]['fallback_records']=fb.read_text().splitlines() if fb.exists() else []
        aux[label]=[(n,mem) for a,b,n,mem,idx in rem]
    for label in labels:
        rq=req[label];ph=[]
        for line in (directory/'host-phases.tsv').read_text().splitlines():
            call,mode,rc,tid,name,pos,a,b=line.split();call,rc,tid,pos,a,b=map(int,(call,rc,tid,pos,a,b))
            if rq['request_ns']<=call<=rq['return_ns']:
                assert mode==rq['mode'] and rc==0 and rq['request_ns']<=a<=b<=rq['return_ns']
                ph.append(dict(name=name,pos=pos,start_ms=ms(a-rq['request_ns']),end_ms=ms(b-rq['request_ns']),duration_ms=ms(b-a)))
        for name in ('apply','set_inputs'):
            assert [v['pos'] for v in ph if v['name']==name and v['pos']>=0]==[639,767],(label,name,ph)
        assert sum(x['name']=='native_process' for x in ph)==1
        assert sum(x['name']=='output_ready' for x in ph)==1
        if rq['mode']!='A':assert sum(x['name']=='alloc' for x in ph)==1 and sum(x['name']=='build' for x in ph)==2
        buf=[]
        for line in (directory/'workspace.tsv').read_text().splitlines():
            a,b,rc,du,u,dh,h=line.split()
            if rq['request_ns']<=int(a)<=int(b)<=rq['return_ns']:
                assert rc=='0' and (du,dh)==('CUDA0','CPU');buf.append({'cuda':int(u),'cpu':int(h),'start_ms':ms(int(a)-rq['request_ns']),'end_ms':ms(int(b)-rq['request_ns'])})
        assert len(buf)==(2 if rq['mode']=='A' else 1)
        cases[label]['cpu_phases']=ph;cases[label]['workspace']=buf
        cases[label]['sum_separate_phases_ms']={k:sum(z['duration_ms'] for z in ph if z['name']==k) for k in ('apply','build','set_inputs','alloc')}
    def signature(rows):
        return hashlib.sha256(json.dumps(rows,separators=(',',':')).encode()).hexdigest()
    proofs={}
    for label in labels:
        r=placement[label]
        order=[(il,p,oi,bs,off,n) for (il,p,oi,bs,off,n),buf,stage,b in r]
        order_gpu=[e[0] for e in sorted(r,key=lambda e:e[3])]
        nodes=[(il,p,buf,stage) for op,il,p,buf,stage in consumer if lookup(req_lo,req_hi,slo[op],shi[op])==labels.index(label)]
        size_order=[(n,flags) for a,b,n,flags,idx in sorted(h2d[label])]
        cases[label]['placement']={'tracked':len(r),'host_order':signature(order),'device_order':signature(order_gpu),
          'buffer_and_relative_stage':signature([(key,buf,stage) for key,buf,stage,b in r]),
          'consumer_order_and_stage':signature(nodes),'whole_size_and_memkind_order':signature(size_order)}
    for i in (1,2):
        f='F'+str(i);r='R'+str(i)
        left=placement[f];right=placement[r]
        lm={key:(buf,stage) for key,buf,stage,b in left};rm={key:(buf,stage) for key,buf,stage,b in right}
        assert len(lm)==len(left) and len(rm)==len(right)
        common=lm.keys() & rm.keys()
        proof=cases[f]['placement'];other=cases[r]['placement']
        proofs[f+'-'+r]={'common':len(common),'same_keys':lm.keys()==rm.keys(),
            'matching_buffer_ids':sum(lm[k][0]==rm[k][0] for k in common),
            'matching_relative_stages':sum(lm[k][1]==rm[k][1] for k in common),
            'both_match':sum(lm[k]==rm[k] for k in common),
            'orders':{k:proof[k]==other[k] for k in ('host_order','device_order','consumer_order_and_stage','whole_size_and_memkind_order')},
            'same_workspace_sizes':[(v['cuda'],v['cpu']) for v in cases[f]['workspace']]==[(v['cuda'],v['cpu']) for v in cases[r]['workspace']]}
    for v in cases.values():
        v['saved_vs_A_B']=cases['A1']['all_HtoD']['bytes']-v['all_HtoD']['bytes']
    return dict(labels=labels,rows=capture['rows'],joined_GGUF_uploads=len(upload),joined_consumer_nodes=len(consumer),
                joined_graph_submissions=len(sub),lost=capture['dropped'],matched_target_ranges=True,cases=cases,placement_comparison=proofs)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('--output',type=Path)
    a=ap.parse_args();root=a.root.resolve();e=root/'evidence';er=j(e/'route-input.json')
    out=activities(root,e,j(root/'PLAN.json'),set(er['first']),set(er['second']))
    if a.output:save(a.output,out)
    else:print(json.dumps(out,indent=2))
if __name__=='__main__':main()
