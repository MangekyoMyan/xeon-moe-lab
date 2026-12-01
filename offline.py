"""Replay saved data from this experiment on a CPU with Python 3.11+."""
import argparse, gzip, hashlib, json, math, struct, subprocess, sys
from pathlib import Path
from summarize import collect
def j(p):return json.loads(p.read_bytes())
def sha(b):return hashlib.sha256(b).hexdigest()
def idsha(ids):return sha(struct.pack('<'+'i'*len(ids),*ids))
def replay(root,base=None):
    e=root/'evidence';m=j(root/'MANIFEST.json')
    found={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file() and '.git' not in p.parts and '__pycache__' not in p.parts and p!=root/'MANIFEST.json'}
    assert found==set(m)
    for n,v in m.items():
        b=(root/n).read_bytes();assert len(b)==v['bytes'] and sha(b)==v['sha256'],n
    index=j(e/'numeric-index.json');blobs={}
    for p in (root/'numeric').glob('*.gz'):
        b=gzip.decompress(p.read_bytes());assert sha(b)==p.stem;blobs[p.stem]=b
    assert set(blobs)=={v['sha256'] for v in index.values()}
    checked=set()
    for n,v in index.items():
        b=blobs[v['sha256']];assert len(b)==v['bytes']
        if v['sha256'] in checked:continue
        checked.add(v['sha256'])
        if n.endswith('.ids'):
            ids=struct.unpack('<768i',b);assert min(ids)>=0 and max(ids)<384 and all(len(set(ids[i:i+6]))==6 for i in range(0,768,6))
        else:
            assert len(b) in (129280*4,655360*4) and all(math.isfinite(x[0]) for x in struct.iter_unpack('<f',b))
    def names(f):
        s=str(f.relative_to(e))+'/'
        return sorted(k[len(s):] for k in index if k.startswith(s))
    def same(a,b,keys):
        assert keys
        for k in keys:assert index[str((a/k).relative_to(e))]==index[str((b/k).relative_to(e))],(a,b,k)
    fixture=j(e/'inputs.json');prefix=fixture['prefix'];suffix=fixture['suffix'];other=fixture['changed'];orig=prefix+suffix
    paths=[orig,prefix+other,orig[:1024]+fixture['restore_suffix'],orig[:954]+other[320:410],prefix+(suffix+other)*2,orig[:1024]+other[:256]]
    count=0
    for p in sorted((e/'trials').glob('*/*/request.json')):
        q=j(p);n=q['len'];cache=q['reply']['timings']['cache_n']
        assert q['reply']['timings']['prompt_n']==n-cache
        assert any(len(seq)>=n and idsha(seq[:n])==q['prompt_sha256'] and idsha(seq[cache:n])==q['suffix_sha256'] for seq in paths),p
        if q['restore']:assert q['restore']['n_restored']==cache
        for cp in q['captures']:assert cp['position']==cp['event']['position'] and cp['event']['bytes']==cp['size']
        log=p.parent/'native.log'; complete=[v for v in log.read_text().splitlines() if v.startswith('complete ')] if log.exists() else []
        assert len(complete)==int('meta'in q)
        if complete:
            assert complete[0].startswith(f'complete U {q["first"]} ')
            data=list(map(int,complete[0].split(' meta ')[1].split()));x=q['meta']
            assert bool(data[0])==x['retain']==(q['arm']=='R') and data[1:8]==[x[k] for k in ('owner','generation','loans','invalidations','allocations','limit','tensors')]
            assert data[8:]==[s[k] for s in x['slots'] for k in ('before_capacity','size','capacity')]
        count+=1
    marker=j(e/'quality-pass.json');qd=e/'trials'/marker['run']
    for case in ('q1','q2','fixed','live-after-1024','inside','inside-suffix'):
        ref=qd/('A-'+case)
        keys=names(ref) if case.startswith('q') else [k for k in names(ref) if k.startswith('row-')]
        for arm in 'FR':same(ref,qd/(arm+'-'+case),keys)
    for case in marker['cases']:
        ref=qd/('A-'+case['name']);same(ref,qd/('R-'+case['name']),[k for k in names(ref) if k.startswith('row-')])
    q1=qd/'R-q1';q2=qd/'R-q2'
    same(q1,qd/'R-repeat-after-q2-decode',names(q1))
    same(q1,q2,['row-766.f32','layer7-639.f32','layer7-639.ids'])
    for k in ('row-894.f32','layer7-767.f32','layer7-767.ids'):
        actual=[blobs[index[str((d/k).relative_to(e))]['sha256']] for d in (q1,q2)]
        diff=sum(x!=y for x,y in zip(memoryview(actual[0]).cast('I'),memoryview(actual[1]).cast('I')))
        assert diff==j(e/'future-change.json')['R'][k]['different'] and diff>0
    far=qd/'at1024-R';same(qd/'at1024-F',far,names(far))
    assert all(k in names(far) for k in ('row-1279.f32','row-1280.f32'))
    assert j(far/'meta.json')['allocations']==0 and j(far/'request.json')['reply']['timings']['cache_n']==1024
    for arm in 'AFR':
        span=(qd/(arm+'-inside')/'shadow.log').read_text().splitlines()
        assert [tuple(map(int,x.split()[1:3])) for x in span]==[(895,129),(1024,127),(1151,1)]
        for case in ('fixed','inside'):
            rec=j(qd/(arm+'-'+case)/'request.json')['captures'][0]
            assert rec['position']==1024 and rec['sha']==marker['fixed_U']['sha']
    ab=j(e/'discard-pass.json');new=j(e/'recovery-pass.json')
    assert ab['images_before']==ab['images_before_inspection'] and ab['anchor_rechecked']['token_ids_verified']
    assert ab['explicit_error'] in ('generation_failed','native_error') and ab['inspection']['n_saved']==0
    for value in [ab['same_owner_retry'],new['retry']]:
        p=root/value;same(q1,p,names(q1))
        assert j(p/'request.json')['prompt_sha256']==ab['failed_request_sha256']
    live=root/new['restore1024'];same(qd/'A-live-after-1024',live,names(live))
    prior=j(e/'parent-output-hashes.json')
    for name,expected in prior.items():assert index[name]['sha256']==expected
    for k,v in collect(root).items():assert v==j(e/(k+'.json')),k
    for name in ('before','after'):
        pin=j(e/(name+'-pins.json'));assets={(m['name'],m['sha'],m['position']) for c in pin['catalogs'] for m in c['marks'] if m['disk_backup_verified'] and m['ram_image_verified'] and m['resident_pages']==m['total_pages']}
        assert len(assets)==8 and any(z[1]=='d179388f7839d9b2eda1c878f7ec60a4d018bced9bd93b27e91c3beace7b487f' and z[2]==98304 for z in assets)
        if name=='before':original=assets
        else:assert assets==original
    assert j(e/'before-inventory.json')==j(e/'after-inventory.json')
    finish=j(e/'finish.json');assert finish['api_health']=='ok' and finish['disk_images']==14 and finish['return_from_first_start_s']<=3600 and not finish['active_alerts']
    if base is not None:
        result=subprocess.check_output([sys.executable,'-I','-B',str(root/'review-code/audit_cpu.py'),str(base)])
        assert result==(root/'review-code/measurements.json').read_bytes()
    trace=j(e/'trace-summary.json')
    return dict(files=len(m),requests=count,timing_blocks=6,numerical_files=len(index),unique_numerical_payloads=len(blobs),
                genuine_other_position=1024,matched_parent_outputs=len(prior),trace_requests=len(trace['labels']),
                correlated_uploads=trace['joined_GGUF_uploads'],CUPTI_records=trace['rows'],saved_images_compared=6,
                same_context_and_fresh_process_recovery=True,ram_pins=8,disk_images=14,ordinary_api=finish['api_health'],optional_review_replayed=base is not None)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('root',nargs='?',type=Path,default=Path(__file__).resolve().parent);ap.add_argument('--cpu-bundle',type=Path)
    a=ap.parse_args();print(json.dumps(replay(a.root.resolve(),a.cpu_bundle),ensure_ascii=False))
