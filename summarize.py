"""Recompute timing, scratch usage and quality checks from individual saved requests."""
from pathlib import Path
from statistics import median
import struct,json,hashlib,gzip
from outcome import timing,all_sensors
from trace_report import activities
def read(p):return json.loads(p.read_bytes())
def save(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def sections(path):
    lease=None;events={}
    for line in path.read_text().splitlines():
        items=line.split()
        if items[0]=='lease':
            assert lease is None
            lease=dict(zip(('first','retain','complete','owner','generation','loans','invalidations','allocations'),map(int,items[1:]),strict=True))
        else:
            _,arm,name,*nums=items
            start,stop,cpu,minor,major=map(int,nums)
            assert name not in events and stop>=start and cpu>=0
            events[name]=dict(start_ns=start,end_ns=stop,wall_ms=(stop-start)/1e6,cpu_ms=cpu/1e6,minor=minor,major=major)
    assert lease is not None
    return dict(lease=lease,phases=events)
def raw_blob(e,k):
    p=e/k
    if p.exists():return p.read_bytes()
    root=next(x for x in e.parents if (x/'MANIFEST.json').is_file())
    item=read(root/'evidence/numeric-index.json')[str(p.relative_to(root/'evidence'))]
    return gzip.decompress((root/'numeric'/(item['sha256']+'.gz')).read_bytes())

def collect(root):
    e=root/'evidence';plan=read(root/'PLAN.json');quality=read(e/'quality-pass.json')
    trdir=e/'trials'/quality['run']
    routes=[list(struct.unpack('<768i',raw_blob(trdir/'R-q1',f'layer7-{p}.ids'))) for p in (639,767)]
    routes=dict(first=routes[0],second=routes[1],source=str((trdir/'R-q1').relative_to(e)))
    t=timing(root);sensors=all_sensors(root)
    trace=activities(root,e,plan,set(routes['first']),set(routes['second']))
    pairs={};stats={};tgroup=e/'trials'/read(e/'trace-pass.json')['run']
    for folder in sorted(tgroup.iterdir()):
        q=read(folder/'request.json')
        if q['arm']=='A':continue
        v=sections(folder/'meta-sections.log')
        assert bool(v['lease']['retain'])==(q['arm']=='R') and v['lease']['complete']==1
        assert v['lease']['allocations']==q['meta']['allocations']
        a,b,c=[v['phases'][n] for n in ('group0','group1','combined')]
        v['construct']={k:sum(x[k] for x in (a,b,c)) for k in ('wall_ms','cpu_ms','minor','major')}
        pairs[folder.name]=v
    for field in ('construct','sync_in','reset_in','output','sync_out','reset_out','destroy_return'):
        stats[field]={}
        for mode in 'FR':
            series=[(z['construct'] if field=='construct' else z['phases'][field]) for k,z in pairs.items() if k in (mode+'1',mode+'2')]
            stats[field][mode]={k:median(x[k] for x in series) for k in ('wall_ms','cpu_ms','minor','major')}
    ready=sorted(e.glob('*-ready.json'));expected=plan['libllama']
    assert len(ready)>=5 and all(read(f)['identity']['arithmetic_libraries']['libllama.so.0.8.0']==expected for f in ready)
    run=e/'trials'/read(e/'timing-pass.json')['run']
    receipts={p.parent.name:read(p)['meta'] for p in run.glob('*/request.json') if 'meta' in read(p)}
    retained=[v for k,v in receipts.items() if k.startswith('b') and k.endswith('R')]
    assert len(retained)==6 and len({(v['owner'],v['generation']) for v in retained})==1
    assert all(v['allocations']==0 and v['retain'] for v in retained)
    assert len({tuple((slot['size'],slot['capacity']) for slot in v['slots']) for v in retained})==1
    sample_log=[json.loads(line) for line in (e/'sensors.jsonl').read_text().splitlines()]
    memory_points={}
    for name in ('warm-A','warm-F','warm-R',*[f'b{i}-{arm}' for i in range(6) for arm in 'AFR']):
        q=read(run/name/'request.json')
        samples=[v for v in sample_log if v.get('run')==run.name and 'VmRSS' in v]
        before=next((v for v in reversed(samples) if v['ns']<=q['request_ns']),None)
        after=next((v for v in samples if v['ns']>=q['return_ns']),None)
        inside=[v for v in samples if q['request_ns']<=v['ns']<=q['return_ns']]
        def bracket(v,t):
            return None if v is None else {'sample_offset_ms':(v['ns']-t)/1e6,'process_RSS_B':v['VmRSS'],'device_free_B':v.get('device_free_B')}
        memory_points[name]={'before':bracket(before,q['request_ns']),'after':bracket(after,q['return_ns']),
             'inside_RSS_B_range':[min(v['VmRSS'] for v in inside),max(v['VmRSS'] for v in inside)] if inside else [],
             'samples':len(inside)}
    qnumeric=0
    comparisons=[]
    for f in sorted((e/'trials').glob('*/*/*.json')):
        data=read(f)
        if not data or not isinstance(data,dict) or not all(isinstance(v,dict) and 'different' in v for v in data.values()):continue
        assert all(v['different']==0 and not v.get('nonfinite') for v in data.values())
        qnumeric+=len(data);comparisons.append(str(f.relative_to(e)))
    assert qnumeric>90
    abort=read(e/'discard-pass.json');retry=read(e/'recovery-pass.json')
    assert abort['committed_ids_after_error']==0 and not abort['processing'] and abort['retry_meta']['invalidations']==1
    assert abort['before_meta']['owner']==abort['retry_meta']['owner'] and abort['epoch']!=retry['new_epoch'] and retry['prior_epoch']==abort['epoch']
    p1024=read(e/'local-image-bytes.json');assert p1024['all_six_byte_equal'] and p1024['distinct_files']==6
    return {'timing-summary':t,'sensors-summary':sensors,'route-input':routes,'trace-summary':trace,
            'meta-summary':{'individual_sections':pairs,'two_per_arm_median':stats,'warm_timing_meta':retained,
               'timing_receipts':receipts,'process_memory_samples':memory_points,'quality_comparison_files':comparisons,'quality_file_matches':qnumeric}}
if __name__=='__main__':
    import sys
    root=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve()
    for k,v in collect(root).items():save(root/'evidence'/(k+'.json'),v)
