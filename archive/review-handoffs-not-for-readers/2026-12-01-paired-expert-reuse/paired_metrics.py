"""Recompute local timing contrasts, disjoint GPU intervals and observed device allocation peaks."""
from fixture import E,R,j,put,sha,source_check,other_layers
from collections import Counter,defaultdict
from statistics import median,mean
import gzip,hashlib,json,math,struct
ROW=struct.Struct('<8I4Q')
def union(values):
    merged=[]
    for a,b in sorted(values):
        if b<=a:continue
        if merged and a<=merged[-1][1]:
            merged[-1]=(merged[-1][0],max(merged[-1][1],b))
        else:merged.append((a,b))
    return merged
def overlap(left,right):
    result=[];i=k=0
    while i<len(left) and k<len(right):
        a,b=left[i];c,d=right[k]
        if max(a,c)<min(b,d):result.append((max(a,c),min(b,d)))
        if b<=d:i+=1
        else:k+=1
    return result
def duration(v):return sum(b-a for a,b in v)
def stats(values):
    v=sorted(values);n=len(v)
    return dict(n=n,min=v[0],max=v[-1],median=median(v),mean=mean(v),q1=median(v[:n//2] or v),q3=median(v[(n+1)//2:] or v),
                positive=sum(x>0 for x in v),negative=sum(x<0 for x in v))
def rows(mode):
    root=E/mode;raw=gzip.decompress((root/'activity.bin.gz').read_bytes());meta=j(root/'complete.json');identity=j(root/'trace-file.json')
    assert sha(root/'activity.bin.gz')==identity['compressed_sha256'] and hashlib.sha256(raw).hexdigest()==identity['raw_sha256']
    assert len(raw)==identity['bytes']==ROW.size*meta['rows'] and meta['errors']==meta['overflow']==meta['dropped']==0 and not meta['unexpected']
    return list(ROW.iter_unpack(raw)),meta
def timing():
    data=j(E/'timed/measurements.json');assert len(data)==96 and all(d['joined_matches_live']==[True,True] for d in data)
    for v in data:
        assert v['wall_ms']==(v['end_ns']-v['start_ns'])/1e6 and v['start_ns']<=v['range_build_begin']<=v['range_build_end']<=v['end_ns']
        assert v['range_build_ns']==v['range_build_end']-v['range_build_begin']
        assert 0<v['group0_device_ms']<v['group1_device_ms']
        expected=(1883526144,282) if v['mode']=='union' else (2849467392,486)
        assert (v['routed_bytes'],v['routed_copies'])==expected
    families={}
    for fam,ref,cand,n in (('primary','serial','union',12),('same_order','projection_repeat','union',8),('repeat','serial','serial',4)):
        groups=defaultdict(list)
        for r in data:
            if r['family']==fam:groups[r['block']].append(r)
        assert len(groups)==n
        output={}
        for field in ('wall_ms','group0_device_ms','group1_device_ms','range_build_ns'):
            aa=[];bb=[];ds=[];ind=[];ratio=[];pct=[];ordering={False:[],True:[]}
            for block,v in sorted(groups.items()):
                assert [x['index'] for x in v]==[0,1,2,3] and len({x['reverse'] for x in v})==1
                a,b=(v[1:3],v[::3]) if v[0]['reverse'] else (v[::3],v[1:3])
                assert all(x['mode']==ref for x in a) and all(x['mode']==cand for x in b)
                x=mean(r[field] for r in a);y=mean(r[field] for r in b)
                aa.append(x);bb.append(y);ds.append(x-y);ind.append(dict(block=block,ref=x,candidate=y,saved=x-y))
                ratio.append(x/y);pct.append(100*(x-y)/x);ordering[v[0]['reverse']].append(x-y)
            assert len(ordering[False])==len(ordering[True])
            output[field]=dict(reference=stats(aa),candidate=stats(bb),savings=stats(ds),reference_over_candidate=stats(ratio),
                       saved_percent=stats(pct),by_order=dict(ABBA=stats(ordering[False]),BAAB=stats(ordering[True])),blocks=ind)
        families[fam]=output
    return families
def quality():
    out={};receipt=j(E/'timed/quality.json')
    for g in (0,1):
        d=E/f'group{g}';group={}
        for role,src in (('joined','ffn_out-7.bin'),('routed','ffn_moe_out-7.bin'),('shared','ffn_swiglu_limited-7.bin')):
            ref=(d/src).read_bytes();assert all(math.isfinite(t[0]) for t in struct.iter_unpack('<f',ref))
            modes=('serial','union','projection_repeat') if role=='joined' else ('serial','union')
            for mode in modes:
                assert (E/'timed'/f'{mode}-g{g}-{role}.f32').read_bytes()==ref
            for mode in ('serial','union','projection_repeat'):
                recorded=receipt[f'{mode}-g{g}'][role];assert recorded['different']==recorded['nonfinite_values']==0 and recorded['values']==len(ref)//4
            group[role]=dict(values=len(ref)//4,sha256=hashlib.sha256(ref).hexdigest(),verified_files=list(modes))
        out[str(g)]=group
    assert out['0']['joined']['sha256']!=out['1']['joined']['sha256']
    return out
def activestats():
    records,meta=rows('trace');k=meta['types'];names=j(E/'api-names.json')['names'];symbols=j(E/'trace/names.json');raw=j(E/'trace/measurements.json')
    plan=j(E/'fixture-plan.json');out={}
    def api(x):return names['runtime' if x[0]==k['runtime'] else 'driver'].get(str(x[1]),'?')
    for trial in raw:
        lo=trial['start_ns'];hi=trial['end_ns'];m=trial['mode']
        assert trial['joined_matches_live']==[True,True]
        device=[r for r in records if r[0] in (k['kernel'],k['copy'],k['peer']) and r[9]>lo and r[8]<hi]
        apirows=[r for r in records if r[0] in (k['driver'],k['runtime']) and r[10]==0 and r[8]>=lo and r[9]<=hi]
        assert all(lo<=r[8]<r[9]<=hi for r in device)
        h2d=[r for r in device if r[0] in (k['copy'],k['peer']) and r[1]==1]
        allk=[r for r in device if r[0]==k['kernel']]
        ops=[];approved=[];matched_k=[];last_gpu_end=0;groups_done={};all_sizes=Counter()
        for op in trial['ops']:
            a,b=op['begin'],op['end'];assert lo<=a<=b<=hi
            proj=op['projection'];g=op['group']
            candidates=[r for r in apirows if a<=r[8]<=r[9]<=b]
            if op['kind']=='copy':
                source=plan['union_ranges'] if g<0 else plan['separate_ranges'][g]
                exact=source[f'blk.7.ffn_{proj}_exps.weight'];assert op['ranges']==exact
                calls=[r for r in candidates if api(r)=='cudaMemcpyAsync_v3020']
                ids={r[5] for r in calls}
                selected=sorted((r for r in h2d if r[5] in ids or r[6] in ids),key=lambda x:x[8])
                assert len(calls)==len(ids)==op['count']==len(exact) and [r[10] for r in selected]==[x[1] for x in exact],(m,proj,g,len(calls),len(selected))
                assert all(r[7]>>16==2 and (r[7]&65535)==3 for r in selected)
                assert sum(r[10] for r in selected)==op['bytes']
                approved.extend(selected);all_sizes.update(r[10] for r in selected)
            else:
                calls=[r for r in candidates if 'LaunchKernel' in api(r) or 'GraphLaunch' in api(r)]
                ids={r[5] for r in calls}
                selected=sorted((r for r in allk if r[5] in ids),key=lambda x:x[8])
                assert selected,(m,proj,g,'kernel correlation')
                matched_k.extend(selected)
                if proj=='down':groups_done[str(g)]=max(r[9] for r in selected)-lo
            start=min(r[8] for r in selected);end=max(r[9] for r in selected)
            assert start>=last_gpu_end,(m,'unordered GPU op',proj,g,start-last_gpu_end)
            last_gpu_end=end
            ops.append(dict(kind=op['kind'],projection=proj,group=g,start_relative_ns=start-lo,end_relative_ns=end-lo,
                       n=len(selected),device_union_ns=duration(union((r[8],r[9]) for r in selected)),streams=sorted({r[4] for r in selected}),
                       bytes=sum(r[10] for r in selected) if op['kind']=='copy' else 0))
        assert len(matched_k)==len(set(matched_k))==len(allk) and len(approved)==len(set(approved))
        expected_seq=[]
        if m=='serial':
            for g in (0,1):
                for proj in ('gate','up','down'):expected_seq.extend([('copy',proj,g),('compute',proj,g)])
        else:
            for proj in ('gate','up','down'):
                if m=='union':expected_seq.append(('copy',proj,-1))
                for g in (0,1):
                    if m=='projection_repeat':expected_seq.append(('copy',proj,g))
                    expected_seq.append(('compute',proj,g))
        assert [(o['kind'],o['projection'],o['group']) for o in ops]==expected_seq
        routed_bytes=sum(r[10] for r in approved)
        used=set(approved);other=[r for r in h2d if r not in used]
        assert routed_bytes==trial['routed_bytes'] and len(used)==trial['routed_copies']
        gpu_k=union((r[8],r[9]) for r in allk);gpu_c=union((r[8],r[9]) for r in device if r[0]!=k['kernel'])
        joint=duration(overlap(gpu_k,gpu_c));kk=duration(gpu_k);cc=duration(gpu_c)
        out[m]=dict(ops=ops,trial_ns=hi-lo,weight_bytes=routed_bytes,weight_copy_count=len(approved),
           total_HtoD_bytes=sum(r[10] for r in h2d),nonweight_HtoD_bytes=sum(r[10] for r in other),
           nonweight_HtoD_size_counts=dict(sorted(Counter(r[10] for r in other).items())),
           direction_counts={str(i):sum(r[0]==k['copy'] and r[1]==i for r in device) for i in (1,2,8)},
           group_last_kernel_ns=groups_done,kernels=len(allk),kernel_histogram=dict(Counter(symbols[r[1]] for r in allk)),
           kernel_only_ns=kk-joint,copy_only_ns=cc-joint,both_ns=joint,neither_ns=hi-lo-kk-cc+joint,
           routed_copy_gpu_union_ns=duration(union((r[8],r[9]) for r in approved)),sum_routed_and_all_other_fulfills=True,
           streams_of_routed_copies=sorted({r[4] for r in approved}),streams_of_kernels=sorted({r[4] for r in allk}))
    assert set(out)=={'serial','union','projection_repeat'}
    assert all(v['kernel_histogram']==out['serial']['kernel_histogram'] for v in out.values())
    return dict(trials=out,raw_records=meta['rows'],dropped=meta['dropped'],bytes_removed=out['serial']['weight_bytes']-out['union']['weight_bytes'],
         total_HtoD_reduction=out['serial']['total_HtoD_bytes']-out['union']['total_HtoD_bytes'])

def allocation_stats():
    raw,meta=rows('memory');m=j(E/'memory/memory.json');cp=m['checkpoints']
    layout=m['layout'];activation=m['group_activation_bytes']
    assert activation[0]==activation[1]==j(E/'prior-one-group-memory.json')['buffers']['tensor_activations']
    assert layout['physical_stage']==1741160546 and layout['shared_weights']==31887616
    # A MEMORY4 DEVICE record has separate allocation and release, common anonymized allocation ID,
    # byte length and monotonic timestamp. The process context predates this observation.
    device=sorted((r for r in raw if r[0]==meta['types']['memory'] and r[6]==3),key=lambda r:r[8])
    active={};total=peak=0;points=[];events=[];allocations=Counter()
    for v in device:
        op,t,n,ident=v[1],v[8],v[10],v[11]
        assert t and ident and n and meta['armed']<=t<=meta['stop']
        key=(v[2],v[3],ident)
        if op==1:
            assert key not in active;active[key]=n;total+=n;allocations[n]+=1
        else:
            assert op==2 and active.pop(key)==n;total-=n
        peak=max(peak,total);points.append((t,total));events.append(dict(mono_ns=t,operation=op,requested_bytes=n,live_DEVICE_bytes=total))
    assert not active and total==0
    def level(t):
        return next((n for clock,n in reversed(points) if clock<=t),0)
    def high(a,b):
        return max([level(a)]+[n for t,n in points if a<t<=b])
    one=high(meta['armed'],cp['one_group_warm']['mono_ns'])
    two=high(cp['one_group_warm']['mono_ns'],cp['end_of_trials']['mono_ns'])
    assert two-one==activation[1] and peak==two
    assert allocations[layout['physical_stage']]==1 and allocations[activation[0]]==2
    work=two-layout['physical_stage']-layout['shared_weights']-sum(activation)
    assert work>=0
    mode_peaks={k:high(cp['before_'+k]['mono_ns'],cp['after_'+k]['mono_ns']) for k in ('serial','union','projection_repeat')}
    assert all(v==two for v in mode_peaks.values())
    memstats=Counter((r[1],r[6]) for r in raw)
    layer_detail=dict(input_F32=5120*128*4,ID_backing_I32=384*128*4,router_coeff_F32=6*128*4,
                      three_routed_gate_up_activation=3*2304*6*128*4,two_routed_down_and_weighted=2*5120*6*128*4,
                      five_ordered_sums_including_routed_output=5*5120*128*4,
                      three_shared_gate_up_activation=3*2304*128*4,shared_down=5120*128*4,merged_output=5120*128*4)
    assert sum(layer_detail.values())==activation[0]
    return dict(layout=layout,per_group_breakdown=layer_detail,one_group_device_allocation_peak=one,two_group_device_allocation_peak=two,
        added_DEVICE_peak=two-one,mode_DEVICE_highwater=mode_peaks,other_device_allocations_at_peak=work,
        allocated_DEVICE_events=len(device),all_memory_events=meta['rows'],unmatched_DEVICE_events=0,DEVICE_ledger=events,
        observed_memory_kind_counts={f'op_{op}_kind_{k}':c for (op,k),c in memstats.items()},
        static_device_allocation_bytes=sum(r[10] for r in raw if r[1]==1 and r[6]==6),
        cuda_one_warm_device_used=cp['one_group_warm']['cuda_used'],cuda_two_warm_device_used=cp['two_groups_warm']['cuda_used'],
        cuda_highest_sample=max(q['cuda_used'] for q in cp.values()),
        cuda_extra_same_process_warm=cp['two_groups_warm']['cuda_used']-cp['one_group_warm']['cuda_used'],
        host_one_warm_RSS=cp['one_group_warm']['host']['VmRSS'],host_two_warm_RSS=cp['two_groups_warm']['host']['VmRSS'],
        added_host_warm_RSS=cp['two_groups_warm']['host']['VmRSS']-cp['one_group_warm']['host']['VmRSS'],
        highest_sampled_host_VmHWM=max(v['host']['VmHWM'] for v in cp.values()),host_registered_bytes=layout['host_registered'],additional_registered_weight_bytes=0)

def results():
    plan=source_check();extra=other_layers()
    assert plan==j(E/'fixture-plan.json') and extra==j(E/'multi-layer-estimate.json')
    before=j(E/'group0/routes.json')['ordered'];a,b=map(Counter,before[:2]);freq=a+b
    assert max(freq.values())>1
    counts=dict(per_group_singleton_instances=[sum(x==1 for x in a.values()),sum(x==1 for x in b.values())],
                after_union_singleton_instances=sum(x==1 for x in freq.values()))
    meta=allocation_stats()
    active=activestats();times=timing()
    all_pairs=[v for layer in extra['layers'].values() for v in layer]
    separate=sum(v['separate'] for v in all_pairs);combined=sum(v['one_upload'] for v in all_pairs)
    final=j(E/'final.json');assert final['health']=='ok' and final['ram_pins']==8 and final['initial_disk_images']==14 and final['new_disk_images']==0
    old=j(E/'recomputed-local.json');routes=j(E/'recomputed-routes.json');assert routes['disjoint_pairs'][0]['candidate_saved_bytes']==active['bytes_removed']==plan['saved_bytes']
    return dict(prior_review=dict(overlapping_first_gate=old['trace']['overlap']['overlapping_gate_records'],first_separate_model_run=False,
                previous_overlap_ms=old['trace']['overlap']['all_overlap_ns']/1e6,previous_paired_mean_ms=old['confirm']['native_vs_overlap']['mean_ms'],
                previous_paired_median_ms=old['confirm']['native_vs_overlap']['median_ms'],low_frequency_candidate_payload_B=routes['paired_singleton_payload_bytes']),
            layer=7,groups=[0,1],unique=plan['unique'],common=plan['common'],union=plan['union'],range_comparison=dict(
                separate=sum(plan['separate_bytes']),union=plan['union_bytes'],saved=plan['saved_bytes'],ratio_saved=plan['saved_bytes']/sum(plan['separate_bytes']),
                separate_copies=sum(len(v) for xs in plan['separate_ranges'] for v in xs.values()),union_copies=sum(len(v) for v in plan['union_ranges'].values())),
            quality=quality(),timing=times,trace=active,memory=meta,frequency=counts,
            ancillary=dict(layers=extra['complete_layers'],layer_indices=sorted(map(int,extra['layers'])),route_based_groupwise_bytes=separate,
                route_based_union_bytes=combined,conditional_saved=separate-combined,conditional_fraction=(separate-combined)/separate,
                matches_prior_size_compatible_HtoD=(separate==441152280576)),
            final=dict(position=final['n'],mark=final['mark'],active=final['active'],ram_pins=final['ram_pins'],disk_images=final['initial_disk_images'],
                       ram_bytes=final['ram_bytes'],normal_return_seconds=final['normal_return_seconds'],window_total_seconds=final['total_window_seconds']))
if __name__=='__main__':put(R/'SUMMARY.json',results())
