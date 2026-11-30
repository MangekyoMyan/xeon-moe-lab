"""Non-overlapping CUPTI intervals, paired wall times, and actual routed ranges for one 128-token FFN."""
from pathlib import Path
from collections import Counter,defaultdict
from statistics import median
import gzip,hashlib,itertools,json,math,struct
R=Path(__file__).resolve().parent;E=R/'evidence';ROW=struct.Struct('<8I4Q')
def j(p):return json.loads(p.read_bytes())
def put(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def merge(rows):
    out=[]
    for a,b in sorted(rows):
        if b<=a:continue
        if out and a<=out[-1][1]:out[-1]=(out[-1][0],max(out[-1][1],b))
        else:out.append((a,b))
    return out
def span(v):return sum(b-a for a,b in v)
def intersection(left,right):
    i=k=0;out=[]
    while i<len(left) and k<len(right):
        a,b=left[i];c,d=right[k];lo,hi=max(a,c),min(b,d)
        if lo<hi:out.append((lo,hi))
        if b<=d:i+=1
        else:k+=1
    return out
def stats(v):
    if not v:return None
    ordered=sorted(v);half=len(ordered)//2
    return dict(n=len(v),median=median(v),min=min(v),max=max(v),positive=sum(x>0 for x in v),negative=sum(x<0 for x in v),
                q1=median(ordered[:half] or ordered),q3=median(ordered[(len(v)+1)//2:] or ordered))
def trace_data(kind):
    path=E/kind;meta=j(path/'complete.json');raw=gzip.decompress((path/'activity.bin.gz').read_bytes());tag=j(path/'trace-file.json')
    assert hashlib.sha256(raw).hexdigest()==tag['sha256'] and len(raw)==tag['bytes']==meta['rows']*ROW.size
    assert meta['errors']==meta['dropped']==meta['overflow']==0 and not meta['unexpected']
    return meta,list(ROW.iter_unpack(raw))
def positive():
    m,d=trace_data('positive');k=m['types'];ks=[r for r in d if r[0]==k['kernel']];cs=[r for r in d if r[0]==k['copy'] and r[1]==1]
    assert len(ks)==len(cs)==1 and cs[0][10]==64*1024**2 and cs[0][4]!=ks[0][4]
    overlap=span(intersection(merge([(r[8],r[9]) for r in cs]),merge([(r[8],r[9]) for r in ks])))
    assert overlap>0
    return dict(kernel_stream=ks[0][4],copy_stream=cs[0][4],bytes=cs[0][10],overlap_ns=overlap,positive=True,dropped=m['dropped'])
def measure_trace():
    m,raw=trace_data('trace');k=m['types'];rs=j(E/'trace/measurements.json')
    names=j(E/'trace/names.json')
    gg=j(E/'layer-plan.json')['groups'][0]
    upload=gg['projections'][0];sizes=[p[1] for p in upload['ranges']]
    out={}
    for v in rs:
        name=v['mode'];lo=v['start_ns'];hi=v['end_ns'];matched_c=[];matched_k=[];ks=[];cs=[]
        # CUPTI 12.9's default thread identifier on this host is not Linux gettid().
        # Map the two instrumented submitters through their bounded API calls and actual CBIDs.
        api_names=j(E/'previous-trace/evidence/api-names.json')['names']
        def api_name(h):
            return api_names.get("runtime" if h[0]==k['runtime'] else "driver",{}).get(str(h[1]),"")
        copy_calls=[h for h in raw if h[0]==k['runtime'] and api_name(h)=="cudaMemcpyAsync_v3020" and
                    v['gate_copy_submit_begin']<=h[8]<=h[9]<=v['gate_copy_submit_end'] and h[10]==0]
        launches=[h for h in raw if h[0] in (k['driver'],k['runtime']) and api_name(h) in
                  ("cuLaunchKernel","cudaLaunchKernel_v7000","cudaGraphLaunch_v10000") and
                  v['shared_submit_begin']<=h[8]<=h[9]<=v['shared_submit_end'] and h[10]==0]
        assert len(copy_calls)==len(sizes) and len({h[7] for h in copy_calls})==1 and len({h[7] for h in launches})==1
        copy_cids={h[5] for h in copy_calls};compute_cids={h[5] for h in launches}
        assert (copy_calls[0][7]==launches[0][7])==(v['copy_tid']==v['host_tid'])
        all_h2d=0;cut_c=0;cut_k=0
        for row in raw:
            kind,typ,dev,ctx,stream,cid,aux,bits,a,b,amount,_=row
            if kind not in (k['kernel'],k['copy'],k['peer']) or b<=lo or a>=hi:continue
            if not(lo<=a<=b<=hi):
                if kind==k['kernel']:cut_k+=1
                else:cut_c+=1
            interval=(max(a,lo),min(b,hi))
            if kind==k['kernel']:
                ks.append(interval)
                if cid in compute_cids:
                    matched_k.append((a,b,stream,names[typ],cid))
            else:
                cs.append(interval)
                if typ!=1:continue
                all_h2d+=amount
                if cid in copy_cids or (kind==k['copy'] and aux in copy_cids):
                    matched_c.append((a,b,stream,amount,cid))
        assert not cut_c and not cut_k
        matched_c.sort();matched_k.sort()
        assert [r[3] for r in matched_c]==sizes,(name,'gate upload',len(matched_c),len(sizes))
        assert matched_k,(name,'missing shared computation')
        ku=merge(ks);cu=merge(cs)
        gate=merge([(a,b) for a,b,*_ in matched_c]);shared=merge([(a,b) for a,b,*_ in matched_k])
        overlap=span(intersection(gate,shared));all_overlap=span(intersection(ku,cu))
        assert 0<=overlap<=min(span(gate),span(shared)) and overlap<=all_overlap
        out[name]=dict(wall_ns=hi-lo,total_h2d_bytes=all_h2d,total_kernel_ns=span(ku),total_copy_ns=span(cu),all_overlapped_ns=all_overlap,
             kernel_only_ns=span(ku)-all_overlap,copy_only_ns=span(cu)-all_overlap,neither_ns=hi-lo-span(ku)-span(cu)+all_overlap,
             target_ranges=len(matched_c),gate_bytes=sum(x[3] for x in matched_c),gate_ns=span(gate),shared_kernel_ns=span(shared),
             target_overlap_ns=overlap,shared_fraction_overlapped=overlap/span(shared),gate_streams=sorted({r[2] for r in matched_c}),
             shared_streams=sorted({r[2] for r in matched_k}),shared_kernel_count=len(matched_k),
             copy_CUPTI_thread=copy_calls[0][7],shared_CUPTI_thread=launches[0][7],copy_Linux_TID=v['copy_tid'],shared_Linux_TID=v['host_tid'],
             gate_intervals_relative_ns=[[a-lo,b-lo] for a,b in gate],
             shared_intervals_relative_ns=[[a-lo,b-lo] for a,b in shared],
             shared_kernels=dict(Counter(r[3] for r in matched_k)),actual_routed_h2d=gg['total_bytes'])
    baseline=out['native_serial']
    assert all(v['shared_kernels']==baseline['shared_kernels'] and v['total_h2d_bytes']==baseline['total_h2d_bytes'] for v in out.values())
    return dict(modes=out,dropped=m['dropped'],raw_rows=m['rows'])
def first_period():
    rows=j(E/'timed/measurements.json');out={}
    expected=j(E/'layer-plan.json')['group0_copy_bytes']
    assert all(r['h2d_bytes']==expected and r['same_local_output'] and r['same_live_output'] for r in rows)
    for name,first,second in (('primary','serial','overlap'),('order_control','early_serial','overlap'),('native_control','native_serial','serial'),('repeat','serial','serial')):
        groups=defaultdict(list);av=[];bv=[];da=[];rat=[]
        for v in rows:
            if v['set']==name:groups[v['pair']].append(v)
        for _,g in sorted(groups.items()):
            assert len(g)==2
            if name=='repeat':a,b=[v['wall_ms'] for v in g]
            else:
                each={v['mode']:v['wall_ms'] for v in g};a,b=each[first],each[second]
            av.append(a);bv.append(b);da.append(a-b);rat.append(a/b)
        out[name]=dict(reference=first,candidate=second,reference_ms=stats(av),candidate_ms=stats(bv),savings_ms=stats(da),ratios=stats(rat),paired_ms=da)
    return dict(trials=len(rows),comparisons=out)
def confirm_period():
    path=E/'confirm/measurements.json'
    if not path.exists():return None
    rows=j(path);assert len(rows)==128
    expected=j(E/'layer-plan.json')['group0_copy_bytes']
    assert all(v['same_live_output'] and v['h2d_bytes']==expected for v in rows)
    out={}
    for name,ref in [('native_vs_overlap','native_serial'),('matched_order','early_serial'),('same_mode','native_serial')]:
        g=defaultdict(list)
        for x in rows:
            if x['set']==name:g[x['block']].append(x)
        ds=[];av=[];bv=[];od={}
        for k,v in sorted(g.items()):
            assert [x['index'] for x in v]==[0,1,2,3]
            ends=(v[0]['wall_ms']+v[3]['wall_ms'])/2
            middle=(v[1]['wall_ms']+v[2]['wall_ms'])/2
            a,b=(middle,ends) if v[0]['reversed'] else (ends,middle)
            assert all(x['mode']==ref for x in (v[1:3] if v[0]['reversed'] else [v[0],v[3]]))
            ds.append(a-b);av.append(a);bv.append(b);od[str(k)]=a-b
        out[name]=dict(reference=ref,reference_ms=stats(av),candidate_ms=stats(bv),savings_ms=stats(ds),per_block=od,
                       ratio=stats([a/b for a,b in zip(av,bv)]))
    return dict(trials=len(rows),blocks=out)
def union_reuse():
    ids=j(E/'layer/routes.json')['ordered'];plan=j(E/'layer-plan.json');m=j(E/'model-layer.json')
    sets=[set(o) for o in ids]
    def count(s):
        groups=[list(x) for _,x in itertools.groupby(enumerate(sorted(s)),key=lambda z:z[1]-z[0])]
        return len(s)*sum(v['stride'] for k,v in m.items() if '_exps.' in k)+3*512*sum(z[-1][1]!=383 for z in groups)
    actual=sum(count(x) for x in sets);combined=0;rows=[]
    for i in range(0,8,2):
        a,b=sets[i:i+2];both=a|b;one=count(both);combined+=one
        rows.append(dict(left=i,right=i+1,unique_left=len(a),unique_right=len(b),common=len(a&b),union=len(both),current_bytes=count(a)+count(b),if_reused_bytes=one))
    assert actual==sum(x['total_bytes'] for x in plan['groups'])
    return dict(current_actual_bytes=actual,hypothetical_paired_bytes=combined,possible_saved_with_padding=actual-combined,
             possible_fraction=(actual-combined)/actual,disjoint_pairs=rows,payload_only_possible=plan['disjoint_pair_reusable_bytes'])
def exact_checks():
    src=E/'layer';timed=E/'timed'
    result={}
    for ref,names in [('ffn_out-7.bin',['serial-joined.f32','overlap-joined.f32','early_serial-joined.f32','native_serial-joined.f32']),
           ('ffn_moe_out-7.bin',['routed.f32']),('ffn_swiglu_limited-7.bin',['shared-activation.f32'])]:
        raw=(src/ref).read_bytes()
        assert all(math.isfinite(x[0]) for x in struct.iter_unpack('<f',raw))
        for name in names:
            cand=(timed/name).read_bytes();assert cand==raw,name
        result[ref]=dict(values=len(raw)//4,sha256=hashlib.sha256(raw).hexdigest(),byte_equal=names)
    return result
def capture_check():
    old=j(E/'previous-trace/evidence/input-control.json');opened=j(E/'capture-open.json')['initialize']['first_recovery']
    turn=j(E/'capture-request.json');assert turn['input_sha']==old['full_sha256']
    assert opened['replayed']==0 and opened['from_position']==98304 and opened['restore_tier']=='host_ram' and opened['exact_head']
    assert opened['native_restore_receipt']['filename']=='.ram-'+old['source_image']+'.slot'
    assert turn['answer']['timings']['cache_n']==98304 and turn['answer']['timings']['prompt_n']==1024
    raw=j(E/'layer/ranges.json');model=j(E/'model-layer.json');plan=j(E/'layer-plan.json')
    route=j(E/'layer/routes.json');dag=j(E/'layer/dag.json');graphs=j(E/'layer/graphs.json')
    node={t['name']:t for t in dag};receipts=[]
    for group,entry in enumerate(plan['groups']):
        ordered=route['ordered'][group];assert len(ordered)==768 and all(len(set(ordered[i:i+6]))==6 for i in range(0,768,6))
        used=set(ordered);assert len(used)==entry['unique'] and max(used)<384 and min(used)>=0
        for pr in entry['projections']:
            n=pr['tensor'];spec=model[n];w=spec['stride'];rows=[r for r in raw if r['group']==group and n in r['name']]
            actual=set();by=0
            assert [[r['offset'],r['bytes']] for r in rows]==pr['ranges']
            for r in rows:
                off=r['offset'];size=r['bytes'];assert r['source_file']==spec['file'] and spec['offset']+off==r['source_offset']
                assert off%w==0 and r['stride']==w and r['backend']=='CUDA0'
                first=off//w;count,pad=divmod(size,w);assert count>0 and first+count<=384 and pad==(512 if first+count<384 else 0)
                run=set(range(first,first+count));assert not(actual&run);actual.update(run);by+=size
            assert actual==used and by==pr['bytes']
            if group==0:
                q=n.split('ffn_')[1].split('_')[0];consumer='ffn_moe_'+q+'-7'
                hit=[s for s in graphs if any(v['name']==consumer for v in s['nodes'])];assert len(hit)==1 and hit[0]['backend']=='CUDA0'
                receipts.append(dict(weight=n,upload_first_order=rows[0]['order'],upload_last_order=rows[-1]['order'],consumer=consumer,
                    consumer_dispatch_order=hit[0]['order'],buffer=rows[0]['destination_buffer'],base_offset=rows[0]['destination_base'],ranges=len(rows),bytes=by))
                assert rows[-1]['order']<hit[0]['order']
    for name,info in model.items():
        if '_shexp.' in name:assert node[name]['buffer_owner']=='CUDA0' and node[name]['buffer_usage']==1
    def intersection_bytes(n1,n2):
        a,b=node[n1],node[n2];left=a['buffer_offset'];right=b['buffer_offset']
        return max(0,min(left+a['bytes'],right+b['bytes'])-max(left,right)) if a['buffer_id']==b['buffer_id'] else 0
    assert all(intersection_bytes(a,b)==n for a,others in plan['live_buffer_intersections_bytes'].items() for b,n in others.items())
    assert route['downloads']==[1]*8 and all(x['method']=='existing DtoH after its sync' for x in route['source'])
    weights=[v[0] for v in struct.iter_unpack('<f',(E/'layer/ffn_moe_weights_scaled-7.bin').read_bytes())]
    assert len(weights)==768 and all(math.isfinite(q) and q>0 for q in weights)
    ws=[sum(weights[i:i+6]) for i in range(0,len(weights),6)]
    return dict(group0_consumer_order=receipts,weight_sum_min=min(ws),weight_sum_max=max(ws),
                total_range_records=len(raw),ids_per_token=6,groups=8,unique_experts=[v['unique'] for v in plan['groups']],
                original_route_readback_per_group=route['downloads'],added_tensor_read_bytes=plan['capture_reads_bytes'],
                source_mark='prefix-98304',cache_n=98304,prompt_n=1024,input_sha256=old['full_sha256'],
                explicit_shared_gate_up_activation_bytes=plan['activated_cross_stream_workspace_bytes'])
def results():
    return dict(capture=capture_check(),correctness=exact_checks(),positive=positive(),trace=measure_trace(),
                initial=first_period(),confirmation=confirm_period(),reuse=union_reuse())
if __name__=='__main__':put(R/'SUMMARY.json',results())
