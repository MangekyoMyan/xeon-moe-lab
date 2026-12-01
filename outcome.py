"""Compute paired request statistics and compare each arm within the same warmed process."""
import json
from pathlib import Path
from statistics import median,mean

def load(p):return json.loads(p.read_bytes())
def metrics(q):
    r=q['reply'];ns=q['request_ns'];t=r['timings']
    return dict(prefill_ms=t['prompt_ms'],first_visible_ms=(r['first_ns']-ns)/1e6 if r['first_ns'] is not None else None,
                client_wall_ms=(q['return_ns']-ns)/1e6,restore_ms=q['restore']['timings']['restore_ms'])
def timing(root):
    e=root/'evidence';rec=load(e/'timing-pass.json');plan=load(root/'PLAN.json')
    src=e/'trials'/rec['run'];orders=plan['timing_orders'];names=['b'+str(i)+'-'+m for i,block in enumerate(orders) for m in block]
    assert len(names)==18 and len(set(tuple(b) for b in orders))==6
    queries={k:load(src/k/'request.json') for k in names}
    assert [k for k,q in sorted(queries.items(),key=lambda z:z[1]['request_ns'])]==names
    assert len({(q['prompt_sha256'],q['suffix_sha256'],q['restore']['filename'],q['restore']['n_read']) for q in queries.values()})==1
    stats={k:metrics(q) for k,q in queries.items()};allkeys=list(next(iter(stats.values())))
    assert all(v['first_visible_ms'] is not None for v in stats.values())
    for k,q in queries.items():
        t=q['reply']['timings'];assert (t['prompt_n'],t['cache_n'],q['restore']['n_restored'],len(q['reply']['sampled']))==(256,639,639,1)
    warm={m:metrics(load(src/('warm-'+m)/'request.json')) for m in 'AFR'}
    arms={m:{k:median(stats[f'b{i}-{m}'][k] for i in range(6)) for k in allkeys} for m in 'AFR'}
    pairs={}
    for a,b in [('F','R'),('A','R'),('A','F')]:
        comparisons={}
        for field in ('prefill_ms','first_visible_ms','client_wall_ms'):
            data=[stats[f'b{i}-{a}'][field]-stats[f'b{i}-{b}'][field] for i in range(6)]
            pct=[100*d/stats[f'b{i}-{a}'][field] for i,d in enumerate(data)]
            by_order={}
            for label,rule in [(a+' first',True),(b+' first',False)]:
                vals=[d for order,d in zip(orders,data) if (order.index(a)<order.index(b))==rule]
                by_order[label]={'n':len(vals),'median_ms':median(vals),'positive':sum(d>0 for d in vals)}
            comparisons[field]=dict(differences_ms=data,median_ms=median(data),mean_ms=mean(data),min_ms=min(data),max_ms=max(data),
                                    positive_blocks=sum(d>0 for d in data),median_percent_of_first=median(pct),by_request_order=by_order)
        pairs[a+'-'+b]=comparisons
    phases={}
    for m in 'FR':
        times=[]
        for i in range(6):
            row=next(x.split() for x in (src/f'b{i}-{m}'/'native.log').read_text().splitlines() if x.startswith('complete '))
            assert row[1:3]==['U','639']
            v=list(map(int,row[3:row.index('meta')]))
            assert v[0]<=v[1]<=v[2]<=v[3]<=v[4]
            times.append(dict(prepare_ms=(v[1]-v[0])/1e6,allocate_check_ms=(v[2]-v[1])/1e6,
                              first_L7_upload_ms=(v[3]-v[0])/1e6,gpu_compute_done_ms=(v[4]-v[0])/1e6,
                              host_input_bytes=v[5:7],device_workspace_bytes=v[7],host_workspace_bytes=v[8]))
        phases[m]={'trials':times,'median':{k:median(x[k] for x in times) for k in ('prepare_ms','allocate_check_ms','first_L7_upload_ms','gpu_compute_done_ms')}}
    return dict(run=rec['run'],orders=orders,measured=18,warmup=warm,arms=arms,paired=pairs,phases=phases)

def all_sensors(root):
    e=root/'evidence';records=[json.loads(l) for l in (e/'sensors.jsonl').read_text().splitlines()];out={}
    def summary(v):
        keys=('device_used_B','device_free_B','sm_MHz','memory_MHz','power_mW','gpu_C','pcie_generation','pcie_width','VmRSS','VmLck','VmPin')
        return {'samples':len(v),'ranges':{k:[min(z[k] for z in v if k in z),max(z[k] for z in v if k in z)] for k in keys if any(k in z for z in v)}}
    for p in sorted(e.glob('*-ready.json')):
        run=p.name.removesuffix('-ready.json');v=[r for r in records if r.get('run')==run]
        out[run]=summary(v)
    if (e/'timing-pass.json').exists():
        run=load(e/'timing-pass.json')['run'];out['timed_requests']={}
        for p in sorted((e/'trials'/run).glob('*/request.json')):
            q=load(p);v=[r for r in records if r.get('run')==run and q['request_ns']<=r['ns']<=q['return_ns']]
            out['timed_requests'][p.parent.name]=summary(v)
    return out

if __name__=='__main__':
    import sys
    root=Path(sys.argv[1]).resolve()
    for f,data in [('timing-summary.json',timing(root)),('sensors-summary.json',all_sensors(root))]:
        (root/'evidence'/f).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(timing(root)['arms'])
