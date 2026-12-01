from constants import *
import collections,statistics,math
def one(folder):
    p=folder/'native.log'
    if not p.is_file():return None
    v=next((x.split() for x in p.read_text().splitlines() if x.startswith('complete ')),None)
    if v is None:return None
    a=list(map(int,v[3:]))
    return dict(mode=v[1],first=int(v[2]),prepare_ms=(a[1]-a[0])/1e6,allocate_ms=(a[2]-a[1])/1e6,
                first_weight_after_ms=(a[3]-a[0])/1e6,compute_done_ms=(a[4]-a[0])/1e6,
                host_inputs_B=a[5:7],cuda_workspace_B=a[7],cpu_workspace_B=a[8],
                count=a[9::3],bytes=a[10::3],offsets=a[11::3])
def main():
    quality=next(p for p in (E/'trials').glob('quality-*') if len(list(p.glob('*/current-A.json')))==8)
    q={}
    for op in ('q1','q2','fixed','resume-live'):
        a=quality/('A-'+op)
        arms={m:j(quality/(m+'-'+op)/'request.json') for m in 'ASU'}
        q[op]=dict(compared_logit_positions=sorted(int(f.name.split('-')[1].split('.')[0]) for f in a.glob('row-*.f32')),
                   total_groups_with_L7_capture=len(list(a.glob('layer7-*.f32'))),
                   same_words=all(not x['different'] and not x.get('nonfinite') for m in 'SU' for x in j(quality/(m+'-'+op)/'current-A.json').values()),
                   sampled={m:x['reply']['sampled'] for m,x in arms.items()},
                   captures={m:[(c['position'],c['size'],c['sha']) for c in x['captures']] for m,x in arms.items()})
    cf=j(E/'restore-check.json');f=next((E/'trials').glob('restore-*/fresh-U/fresh.json'))
    assert all(not v['different'] and not v['nonfinite'] for v in j(f).values())
    out=dict(quality=q,decisive_run=quality.name,actual_group_check={m:one(quality/(m+'-q1')) for m in 'SU'},
             restored_1024=dict(position=cf['point']['position'],size=cf['point']['size'],sha=cf['point']['sha'],fresh_process=True,
                                compared_logits=sorted(j(f).keys()),all_bits_equal=True))
    route=[list(memoryview((quality/'U-q1'/f'layer7-{p}.ids').read_bytes()).cast('i')) for p in (639,767)]
    x,y=map(set,route);out['short_route']=dict(unique=[len(x),len(y)],shared=len(x&y),union=len(x|y))
    if (E/'timing-recomputed.json').exists():
        out['timing']=j(E/'timing-recomputed.json')
        rs=[one(p.parent) for p in (E/'trials').glob('timing-*/b*-*/request.json')]
        out['median_candidate_phases_ms']={m:{k:statistics.median(v[k] for v in rs if v and v['mode']==m) for k in ('prepare_ms','allocate_ms','first_weight_after_ms','compute_done_ms')} for m in 'SU'}
    if (E/'trace-recomputed.json').exists():
        tr=j(E/'trace-recomputed.json')
        out['trace']={m:{k:v[k] for k in ('routed_HtoD','routed_copies','routed_GPU_copy_ms','all_HtoD','all_DtoH','all_gpu_kernels','device_streams')} for m,v in tr.items()}
        t=j(E/'trace/file.json')['run']
        work=[]
        for row in (E/'trace/workspace.tsv').read_text().splitlines():
            begin,end,rc,*data=row.split()
            work.append((int(begin),int(end),{data[i]:int(data[i+1]) for i in range(0,len(data),2)}))
        out['workspace']={}
        for m in 'ASU':
            req=j(E/'trials'/t/m/'request.json')
            out['workspace'][m]=[cap for begin,end,cap in work if req['request_ns']<=begin<=end<=req['return_ns']]
    if (E/'samples.jsonl').exists():
        by=collections.defaultdict(list)
        for row in (E/'samples.jsonl').read_text().splitlines():
            v=__import__('json').loads(row)
            if 'run' in v:by[v['run']].append(v)
        out['samples']={r:dict(n=len(vs),highest_vram_used_B=max(v.get('vram_used',0) for v in vs),lowest_vram_free_B=min((v['vram_free'] for v in vs if 'vram_free' in v),default=None),highest_sample_RSS_B=max(v.get('VmRSS',0) for v in vs)) for r,vs in by.items()}
        individual={}
        for request in sorted((E/'trials').glob('timing-*/b*-*/request.json')):
            v=j(request);observed=[r for r in by[request.parent.parent.name] if v['request_ns']<=r['ns']<=v['return_ns']]
            if observed:
                individual[request.parent.name]=dict(n=len(observed),min_device_free_B=min(x['vram_free'] for x in observed),max_device_used_B=max(x['vram_used'] for x in observed),max_rss_B=max(x['VmRSS'] for x in observed))
        out['timed_memory_samples']=individual
    put(E/'summary.json',out)
if __name__=='__main__':main()
