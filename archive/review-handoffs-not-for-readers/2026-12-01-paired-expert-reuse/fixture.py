"""Prepare and validate the adjacent synthetic groups, directly from their actual model outputs."""
from pathlib import Path
from collections import Counter,defaultdict
import hashlib,itertools,json,shutil,struct,math
R=Path(__file__).resolve().parent
E=R/'evidence'
def j(p):return json.loads(p.read_bytes())
def put(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ranges(ids,width,limit=384):
    ordered=sorted(set(ids))
    if not ordered or min(ordered)<0 or max(ordered)>=limit:raise ValueError("invalid expert selection")
    spans=[]
    for _,run in itertools.groupby(enumerate(ordered),lambda q:q[1]-q[0]):
        seq=[q[1] for q in run];n=len(seq);pad=min(width,512) if seq[-1]+1<limit else 0
        spans.append([seq[0]*width,n*width+pad])
    return spans
def grouped_ranges(selected,widths):
    return {p:ranges(selected,w) for p,w in widths.items()}
def source_check():
    model=j(E/'model-layer.json');old=j(E/'group0/routes.json');new=j(E/'group1/routes.json')
    inp=j(E/'input.json');actual=j(E/'group1/physical-batch.json');op=j(E/'capture-open.json');req=j(E/'capture-request.json')
    import gzip
    prefix=gzip.decompress((E/'base-65536.i32le.gz').read_bytes())+gzip.decompress((E/'base-65536-to-98304.i32le.gz').read_bytes())
    assert len(prefix)==4*98304 and hashlib.sha256(prefix).hexdigest()==inp['prefix_ids_sha256']
    assert hashlib.sha256(prefix+struct.pack('<1024i',*inp['suffix'])).hexdigest()==inp['full_sha256']
    for name,identity in j(E/'prior-group0-files.json')['files'].items():
        path=E/'group0'/name;assert sha(path)==identity['sha256'] and path.stat().st_size==identity['bytes']
    assert actual['observed_group']==1 and actual['ids']==inp['suffix'] and actual['positions']==list(range(98304,99328))
    assert req['input_sha']==inp['full_sha256'] and req['answer']['timings']['cache_n']==98304 and req['answer']['timings']['prompt_n']==1024
    assert op['initialize']['first_recovery']['replayed']==0 and op['initialize']['first_recovery']['restore_tier']=='host_ram'
    assert old['ordered']==new['ordered'] and old['downloads']==new['downloads']==[1]*8
    assert all(v['method']=='existing DtoH after its sync' for v in new['source'])
    for ordered in new['ordered']:
        assert len(ordered)==768 and all(0<=i<384 for i in ordered) and all(len(set(ordered[n:n+6]))==6 for n in range(0,768,6))
    m={n:v['stride'] for n,v in model.items() if '_exps.' in n};obs1=j(E/'group1/ranges.json');obs0=j(E/'group0/ranges.json')
    equivalent=lambda rows:[(r['group'],r['name'],r['offset'],r['bytes'],r['source_file'],r['source_offset']) for r in rows]
    assert equivalent(obs0)==equivalent(obs1)
    stages={}
    for g in (0,1):
        d=E/f'group{g}';cap=j(d/'receipt.json')
        assert cap['rc']==0 and cap['groups']==8 and not cap['faults'] and cap.get('activation_group',0)==g
        assert all((d/f).is_file() and (d/f).stat().st_size==cap['tensors'][f[:-4]]['bytes'] for f in
              ('ffn_norm-7.bin','ffn_moe_weights_scaled-7.bin','ffn_moe_out-7.bin','ffn_swiglu_limited-7.bin','ffn_out-7.bin'))
        w=struct.unpack('<768f',(d/'ffn_moe_weights_scaled-7.bin').read_bytes())
        assert all(math.isfinite(z) and z>0 for z in w) and all(abs(sum(w[n:n+6])-1.5)<1e-5 for n in range(0,768,6))
        stages[str(g)]={}
        for name,width in m.items():
            actual=[q for q in (obs0 if g==0 else obs1) if q['group']==g and name in q['name']]
            assert [[q['offset'],q['bytes']] for q in actual]==ranges(new['ordered'][g],width)
            assert all(q['stride']==width and q['source_file']==model[name]['file'] and q['source_offset']==model[name]['offset']+q['offset'] for q in actual)
            assert len({(q['destination_buffer'],q['destination_base']) for q in actual})==1
            stages[str(g)][name]=dict(destination_buffer=actual[0]['destination_buffer'],base_offset=actual[0]['destination_base'])
    a,b=map(set,new['ordered'][:2]);packed=grouped_ranges(a|b,m);single=[grouped_ranges(u,m) for u in (a,b)]
    total=lambda d:sum(n for rs in d.values() for _,n in rs)
    aa,bb=map(total,single);ub=total(packed)
    assert (len(a),len(b),len(a&b),len(a|b),aa+bb,ub)==(123,113,80,156,2849467392,1883526144)
    assert (E/'group0/ffn_norm-7.bin').read_bytes()!=(E/'group1/ffn_norm-7.bin').read_bytes()
    return dict(layer_index=7,microbatch_tokens=128,top_k=6,physical_groups=[[98304,98431],[98432,98559]],
        input_sha=inp['full_sha256'],unique=[len(a),len(b)],common=len(a&b),union=len(a|b),source_stages=stages,
        separate_ranges=single,union_ranges=packed,separate_bytes=[aa,bb],union_bytes=ub,saved_bytes=aa+bb-ub,
        old_new_ordered_routes_byte_equivalent=True,actual_ranges_equal_across_captures=True,
        new_capture_tensor_read_bytes=sum(x['bytes'] for x in j(E/'group1/receipt.json')['tensors'].values()),
        reference_hashes={str(g):{n:sha(E/f'group{g}'/n) for n in ('ffn_norm-7.bin','ffn_moe_weights_scaled-7.bin','ffn_moe_out-7.bin','ffn_swiglu_limited-7.bin','ffn_out-7.bin')} for g in (0,1)})
def other_layers():
    inventory=j(E/'expert-metadata.json')['rows']
    widths=defaultdict(list)
    for item in inventory:widths[item['layer']].append(item['bytes_per_expert'])
    counts=defaultdict(dict)
    for v in j(E/'group1/host-route-counts.json'):
        assert len(v['counts'])==384 and sum(v['counts'])==6*128
        counts[v['layer']][v['group']]=v['counts']
    checked=j(E/'group1/routes.json')['ordered'];assert all(Counter(checked[g])==Counter({i:n for i,n in enumerate(counts[7][g]) if n}) for g in range(8))
    out={}
    for layer,table in sorted(counts.items()):
        if len(table)!=8:continue
        m=widths[layer];assert len(m)==3
        sets=[{i for i,n in enumerate(table[k]) if n} for k in range(8)]
        def size(a):return sum(n for w in m for _,n in ranges(a,w))
        pairs=[]
        for i in (0,2,4,6):
            a,b=sets[i:i+2]
            pairs.append(dict(groups=[i,i+1],unique=[len(a),len(b)],common=len(a&b),union=len(a|b),
                              separate=size(a)+size(b),one_upload=size(a|b)))
        out[str(layer)]=pairs
    return dict(method='existing host route readbacks, GGUF expert widths, contiguous grouping and end padding; route-derived estimates outside L7',
                complete_layers=len(out),captured_layers=sorted(counts),layers=out)
def prepare():
    src=R/'runs'/j(E/'capture-open.json')['run']/'capture';dst=E/'group1';dst.mkdir(exist_ok=True)
    for p in src.iterdir():
        if p.suffix in ('.json','.bin'):shutil.copyfile(p,dst/p.name)
    p=source_check();put(E/'fixture-plan.json',p);v=other_layers();put(E/'multi-layer-estimate.json',v)
    print(p['unique'],p['saved_bytes'],v['complete_layers'])
if __name__=='__main__':prepare()
