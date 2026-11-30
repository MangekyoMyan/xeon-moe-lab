"""Validate real route IDs, byte ranges and storage lifetimes before replaying any GPU work."""
import gzip,json,hashlib,itertools,struct
from pathlib import Path
from collections import Counter
R=Path(__file__).resolve().parent;E=R/'evidence'
def read(p):return json.loads(p.read_bytes())
def put(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
def main():
    run=R/'runs'/read(E/'capture-open.json')['run'];src=run/'capture';dst=E/'layer';dst.mkdir(exist_ok=True)
    for p in src.iterdir():
        if p.suffix in ('.bin','.json'):(dst/p.name).write_bytes(p.read_bytes())
    s=read(dst/'receipt.json');assert s['groups']==8 and s['rc']==0 and not s['faults']
    captures=s['tensors'];model=read(E/'model-layer.json');r=read(dst/'routes.json');rawranges=read(dst/'ranges.json');dag=read(dst/'dag.json')
    assert all(v['method']=='existing DtoH after its sync' for v in r['source']) and len(r['source'])==8
    ordered=r['ordered'];assert len(ordered)==8
    for ids in ordered:
        assert len(ids)==768 and all(len(set(ids[i:i+6]))==6 for i in range(0,768,6)) and all(0<=k<384 for k in ids)
    sets=[set(group) for group in ordered]
    stage_info=[];lifetimes={}
    for k,t in model.items():
        if '_shexp.' in k:
            hit=next(n for n in dag if n['name']==k);assert hit['buffer_owner']=='CUDA0' and hit['buffer_usage']==1
    for group,used in enumerate(sets):
        items=[v for v in rawranges if v['group']==group];projections=[]
        for name,iterator in itertools.groupby(items,key=lambda v:v['name']):
            prefix=name[name.index('blk.7.'):name.index('.weight')+7];info=model[prefix];stride=info['stride'];assert info['ne'][2]==384
            series=list(iterator);seen=set();actual=0;pad=0
            for x in series:
                assert x['source_file']==info['file'] and x['source_offset']==info['offset']+x['offset'] and x['stride']==stride and x['backend']=='CUDA0'
                off=x['offset'];size=x['bytes'];assert off%stride==0;first=off//stride;n,extra=divmod(size,stride)
                assert n>=1 and extra==(512 if first+n<384 else 0) and first+n<=384
                block=set(range(first,first+n));assert not (seen&block);seen.update(block);actual+=size;pad+=extra
            assert seen==used
            projections.append(dict(tensor=prefix,width=stride,operations=len(series),bytes=actual,padding=pad,
                                ranges=[[x['offset'],x['bytes']] for x in series]))
        assert [p['tensor'].split('ffn_')[1].split('_')[0] for p in projections]==['gate','up','down']
        stage_info.append(dict(group=group,unique=len(used),projections=projections,total_bytes=sum(x['bytes'] for x in projections)))
    def interval(x):return [x['buffer_id'],x['buffer_offset'],x['buffer_offset']+x['bytes']]
    by_name={x['name']:x for x in dag}
    def overlap(a,b):return max(0,min(a[2],b[2])-max(a[1],b[1])) if a[0]==b[0] else 0
    for a in ('ffn_gate-7','ffn_up-7','ffn_swiglu_limited-7','ffn_shexp-7'):
        lifetimes[a]={b:overlap(interval(by_name[a]),interval(by_name[b])) for b in
            ('ffn_norm-7','ffn_moe_topk-7','ffn_moe_weights_scaled-7','CUDA0#blk.7.ffn_gate_exps.weight#0')}
    coeff=captures['ffn_moe_weights_scaled-7'];assert coeff['ne']==[1,6,128,1]
    for name,meta in captures.items():assert (dst/(name+'.bin')).stat().st_size==meta['bytes']
    widths=[m['width'] for m in stage_info[0]['projections']];total_width=sum(widths)
    adjacent=[dict(left=i,right=i+1,common=len(sets[i]&sets[i+1]),union=len(sets[i]|sets[i+1]),
                   separate=len(sets[i])+len(sets[i+1]),shared_payload=len(sets[i]&sets[i+1])*total_width) for i in range(7)]
    non_overlapping=sum(x['shared_payload'] for x in adjacent[::2])
    logical=sum(len(s)*total_width for s in sets)
    primary=dict(model_layer=7,shape=[128,6,384],groups=stage_info,adjacent=adjacent,logical_bytes_eight=logical,
                 disjoint_pair_reusable_bytes=non_overlapping,disjoint_pair_fraction=non_overlapping/logical,
                 live_buffer_intersections_bytes=lifetimes,primary_projection='gate',capture_reads_bytes=sum(m['bytes'] for m in captures.values()),
                 readback_methods=r['source'],activated_cross_stream_workspace_bytes=3*2304*128*4,
                 group0_copy_bytes=stage_info[0]['total_bytes'])
    put(E/'layer-plan.json',primary)
    print('unique',list(map(len,sets)),'first projection',stage_info[0]['projections'][0]['bytes'],'group bytes',stage_info[0]['total_bytes'],'pair reuse',round(non_overlapping/logical,4))
if __name__=='__main__':main()
