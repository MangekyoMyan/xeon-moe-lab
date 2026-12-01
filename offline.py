"""Verify a public full-model integration study using Python 3.11+ and the standard library."""
import array
import collections
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics
import struct

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'evidence'
def get(p):return json.loads(p.read_bytes())
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
    if not __debug__:raise ValueError('Run without -O')
    manifest=get(ROOT/'MANIFEST.json')
    files={str(p.relative_to(ROOT)) for p in ROOT.rglob('*') if p.is_file() and '.git' not in p.parts and '__pycache__' not in p.parts and p.name!='MANIFEST.json'}
    assert files==set(manifest)
    for key,row in manifest.items():
        p=ROOT/key;assert p.stat().st_size==row['bytes'] and sha(p.read_bytes())==row['sha256'],key
    intake=get(DATA/'intake.json')
    assert sha((DATA/'recomputed.json').read_bytes())==intake['independent_json_sha256']==sha((ROOT/'external-review/measurements.json').read_bytes())
    m=get(DATA/'numeric.json')
    numerical={}
    for p in sorted((ROOT/'numeric').glob('*.gz')):
        raw=gzip.decompress(p.read_bytes()); assert sha(raw)==p.stem
        numerical[p.stem]=raw
    assert {v['sha256'] for v in m.values()}==set(numerical)
    fixture=get(DATA/'inputs.json');pref=fixture['prefix'];suffix=fixture['suffix']
    for key,v in m.items():
        raw=numerical[v['sha256']];assert len(raw)==v['bytes']
        name=Path(key).name
        if name.endswith('.ids'):
            assert len(raw)==768*4
            route=struct.unpack('<768i',raw)
            assert all(len(set(route[i:i+6]))==6 for i in range(0,768,6)) and min(route)>=0 and max(route)<384
        elif name.endswith('.f32'):
            assert len(raw)==(655360 if name.startswith('layer7-') else 129280)*4
            assert all(math.isfinite(x[0]) for x in struct.iter_unpack('<f',raw))
    quality={}
    for p in sorted((DATA/'trials').rglob('current-A.json')):
        name=p.parent.name; mode,case=name.split('-',1);run=p.parent.parent
        orig=run/('A-'+case)
        count=0
        for file,diff in get(p).items():
            def data(folder):return numerical[m[str((folder/file).relative_to(DATA))]['sha256']]
            a=data(orig);b=data(p.parent)
            assert a==b and (diff['different']==0) and not diff.get('nonfinite')
            count+=len(a)//4
        quality[run.name+'/'+name]=count
    for p in sorted((DATA/'trials').rglob('future-independent.json')):
        t=p.parent;ref=t.parent/t.name.replace('q2','q1')
        for name in get(p):
            assert m[str((t/name).relative_to(DATA))]==m[str((ref/name).relative_to(DATA))]
    def id_hash(ids):return sha(struct.pack('<%di'%len(ids),*ids))
    base=pref+suffix
    inputs=[base,pref+fixture['changed'],base[:1024]+fixture['restore_suffix'],base[:954]+fixture['changed'][320:410],pref+(suffix+fixture['changed'])*2]
    for p in sorted((DATA/'trials').rglob('request.json')):
        r=get(p);tm=r['reply']['timings']
        assert tm['prompt_n']+tm['cache_n']==r['len']
        assert any(len(ids)>=r['len'] and id_hash(ids[:r['len']])==r['prompt_sha256'] and id_hash(ids[tm['cache_n']:r['len']])==r['suffix_sha256'] for ids in inputs),p
        if p.parent.name in ('A-fixed','S-fixed','U-fixed'):
            capture=r['captures'];assert len(capture)==1 and capture[0]['position']==1024 and capture[0]['event']['processed']==385
            assert capture[0]['sha']==get(DATA/'restore-check.json')['point']['sha']
    
        if r['restore']:assert tm['cache_n']==r['restore']['n_restored']
        for c in r['captures']:assert c['position']==c['event']['position'] and c['size']==c['event']['bytes']
    extra=DATA/'extra.json'
    if extra.exists():
        exp=get(extra);run=DATA/'trials'/exp['run']
        for n in exp['short_lengths']:
            a=run/('A-len'+str(n));u=run/('U-len'+str(n));key=f'row-{639+n-1}.f32'
            assert m[str((a/key).relative_to(DATA))]==m[str((u/key).relative_to(DATA))]
            log=u/'native.log'
            if n>=256:assert log.is_file()
            observed=log.read_text().splitlines() if log.exists() else []
            assert sum(l.startswith('complete ') for l in observed)==int(n>=256)
            receipt=get(u/'request.json')['reply']['timings']
            assert receipt['prompt_n']==n and receipt['cache_n']==639
        for row in exp['queries']:
            p=run/('U-'+row['case'])/'request.json';assert [c['position'] for c in get(p)['captures']]==row['stops']
        if exp['auto_tested']:assert get(DATA/'auto-plan.json')['next_position']==exp['auto_next']
    timings=DATA/'timing-recomputed.json'
    if timings.exists():
        x=get(timings)
        t=next((DATA/'trials').glob('timing-*')); rows=[{k:get(t/f'b{i}-{k}'/'request.json')['reply']['timings']['prompt_ms'] for k in 'ASU'} for i in range(x['blocks'])]
        for first,second in ('AS','SU','AU'):
            key=first+'-'+second; diffs=[r[first]-r[second] for r in rows];assert diffs==x['paired'][key]['native_ms']['block_differences'] and statistics.median(diffs)==x['paired'][key]['native_ms']['median_saved']
    tr=DATA/'trace-recomputed.json'
    if tr.exists():
        import sys
        sys.path.insert(0,str(ROOT/'hardware'))
        import trace_verify
        assert json.loads(json.dumps(trace_verify.run(DATA,save=False)))==get(tr)
        rows=[(DATA/'trace'/('last-'+m+'.f32')).read_bytes() for m in 'ASU']
        assert rows[0]==rows[1]==rows[2] and len(rows[0])==129280*4
        d=DATA/'trace';info=get(d/'file.json');c=get(d/'complete.json');raw=gzip.decompress((d/'activity.bin.gz').read_bytes())
        assert sha(raw)==info['raw_sha256'] and len(raw)==64*c['rows'] and c['dropped']==c['overflow']==c['errors']==0
        ts=collections.defaultdict(list);tt=c['types']
        for k,cb,_,_,stream,corr,_,_,a,b,v,_ in struct.iter_unpack('<8I4Q',raw):
            if k==tt['copy'] and cb in (1,2):ts[cb].append((a,b,v))
        for mode,rec in get(tr).items():
            r=get(DATA/'trials'/info['run']/mode/'request.json')
            for cb,label in [(1,'all_HtoD'),(2,'all_DtoH')]:
                assert sum(v for a,b,v in ts[cb] if r['request_ns']<=a<=b<=r['return_ns'])==rec[label]
            assert sum(x[2] for x in rec['submitted_ranges'])==rec['routed_HtoD']
    if (DATA/'next-recomputed.json').exists():
        import sys
        sys.path.insert(0,str(ROOT/'hardware'))
        import next_verify
        assert next_verify.run(DATA,write=False)==get(DATA/'next-recomputed.json')
    old=get(DATA/'before-inventory.json');new=get(DATA/'after-inventory.json');assert old==new
    pins=lambda name:{(m['name'],m['position'],m['sha']) for c in get(DATA/name)['catalogs'] for m in c['marks'] if m['ram_image_verified'] and m['disk_backup_verified'] and m['resident_pages']==m['total_pages']}
    assert pins('before-pins.json')==pins('after-pins.json') and len(pins('after-pins.json'))==8
    assert sum(sum(bool(b['resident']) for b in c['blobs']) for c in new.values())==14
    end=get(DATA/'finish.json');assert end['api_health']=='ok' and end['return_from_first_start_s']<=3600
    print(json.dumps(dict(files=len(files),unique_numeric_blobs=len(numerical),numeric_paths=len(m),verified_current_A_comparisons=len(quality),timing=timings.exists(),trace=tr.exists(),preserved_marks=8,preserved_images=14,normal_api=end['api_health'])))
if __name__=='__main__':main()
