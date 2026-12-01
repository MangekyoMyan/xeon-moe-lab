"""Recompute the fixed-layer-8 study from the public package. Python 3.11+, standard library."""
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import math
import struct
import sys
from outcome import timing, all_sensors
from trace_report import activities
from memory_report import report as allocation_report
from prep_report import report as prep_report

def read(p):return json.loads(p.read_bytes())
def sha(b):return hashlib.sha256(b).hexdigest()
def idhash(ids):return sha(struct.pack('<'+str(len(ids))+'i',*ids))
def exact(a,b):assert a==b

def replay(root):
    e=root/'evidence';plan=read(root/'PLAN.json')
    m=read(root/'MANIFEST.json')
    found={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file() and '.git' not in p.parts and '__pycache__' not in p.parts and not p==root/'MANIFEST.json'}
    assert found==set(m)
    for n,v in m.items():
        p=root/n;assert p.stat().st_size==v['bytes'] and sha(p.read_bytes())==v['sha256'],n
    fixed=read(e/'quality-pass.json');ref=read(e/'stock-pass.json');nr=read(e/'numeric-index.json')
    content={}
    for p in (root/'numeric').glob('*.gz'):
        raw=gzip.decompress(p.read_bytes());assert sha(raw)==p.stem
        content[p.stem]=raw
    assert set(content)=={v['sha256'] for v in nr.values()}
    def raw(folder,n):
        item=nr[str((folder/n).relative_to(e))]
        return content[item['sha256']]
    def same(a,b,names):
        assert names
        for n in names:assert raw(a,n)==raw(b,n),n
    def keys(folder,prefix):
        base=str(folder.relative_to(e))+'/'
        return sorted(s[len(base):] for s in nr if s.startswith(base+prefix))
    flags=set()
    for n,v in nr.items():
        x=content[v['sha256']]
        assert len(x)==v['bytes']
        if (n.split('/')[-1].startswith('row-') or n.endswith('.f32')) and v['sha256'] not in flags:
            assert len(x) in (129280*4,655360*4) and all(math.isfinite(y[0]) for y in struct.iter_unpack('<f',x))
            flags.add(v['sha256'])
        if n.endswith('.ids'):
            ids=struct.unpack('<768i',x);assert max(ids)<384 and min(ids)>=0 and all(len(set(ids[i:i+6]))==6 for i in range(0,768,6))
    inputs=read(e/'inputs.json');prefix=inputs['prefix'];suffix=inputs['suffix'];future=inputs['changed'];combined=prefix+suffix
    candidates=[combined,prefix+future,combined[:1024]+inputs['restore_suffix'],combined[:954]+future[320:410],prefix+(suffix+future)*2]
    requests=0
    for p in (e/'trials').rglob('request.json'):
        q=read(p);r=q['reply'];t=r['timings'];requests+=1
        assert t['cache_n']+t['prompt_n']==q['len']
        assert any(len(ids)>=q['len'] and idhash(ids[:q['len']])==q['prompt_sha256'] and idhash(ids[t['cache_n']:q['len']])==q['suffix_sha256'] for ids in candidates)
        if q['restore']:assert q['restore']['n_restored']==t['cache_n']
        for cap in q['captures']:assert cap['position']==cap['event']['position'] and cap['size']==cap['event']['bytes']
    quality=e/'trials'/fixed['run']
    first=quality/'A-q1';second=quality/'A-q2';stock=root/ref['reference']
    row_names=keys(first,'row-');layer_names=keys(first,'layer7-')
    assert row_names==[f'row-{i}.f32' for i in (766,767,894,895)]
    same(first,stock,row_names)
    for n,h in read(e/'archived-stock-rows.json')['sha256'].items():assert sha(raw(stock,n))==h
    same(first,quality/'A-repeat',row_names+layer_names)
    same(first,second,['row-766.f32','layer7-639.ids','layer7-639.f32'])
    changes={}
    for n in ('row-894.f32','layer7-767.ids','layer7-767.f32'):
        a=list(struct.iter_unpack('<I',raw(first,n)));b=struct.iter_unpack('<I',raw(second,n))
        changes[n]=sum(x!=y for x,y in zip(a,b))
    assert all(changes.values())
    tests=['q1','q2','fixed','live-after-1024','inside','inside-suffix']+['len'+str(n) for n in plan['short_lengths']]+[c['name'] for c in fixed['cases']]
    for mode in 'ASU':
        for case in tests:
            this=quality/(mode+'-'+case);a=quality/('A-'+case)
            same(this,a,keys(a,'row-'))
            if case in ('q1','q2'):same(this,a,layer_names)
            q=read(this/'request.json')
            hit=case not in ('inside','inside-suffix','live-after-1024') and mode in 'SU'
            if case.startswith('len'):hit=hit and int(case[3:])>=256
            log=this/'native.log'
            rows=[s.split() for s in log.read_text().splitlines() if s.startswith('complete ')] if log.exists() else []
            assert len(rows)==int(hit) and all(s[1:3]==[mode,str(q['first'])] for s in rows),(case,mode)
        s=quality/(mode+'-inside');v=read(s/'request.json')
        assert [c['position'] for c in v['captures']]==[1024] and v['restore']['n_restored']==895
        spans=[line.split() for line in (s/'shadow.log').read_text().splitlines()]
        assert [(int(x[1]),int(x[2])) for x in spans]==[(895,129),(1024,127),(1151,1)]
    for tag,row in read(e/'image-comparisons.json')['comparisons'].items():
        assert row['memcmp_equal'] and len(set(row['separate_files']))==3 and row['position']==1024 and row['ids_sha256']==idhash(combined[:1024])
        case='fixed' if tag=='from639' else 'inside'
        for mode in 'ASU':
            saved=read(quality/(mode+'-'+case)/'request.json')['captures'][0]
            assert (saved['sha'],saved['size'],saved['position'])==(row['sha256'],row['bytes'],1024)
    physical=read(e/'local-image-bytes.json')
    assert physical['distinct_files']==6 and physical['all_six_byte_equal']
    chunks=set()
    for tag,modes in physical['by_case'].items():
        for mode,result in modes.items():
            assert result['file_verified']['token_ids_verified'] and result['ids_sha256']==idhash(combined[:1024])
            assert result['sha256']==read(e/'image-comparisons.json')['comparisons'][tag]['sha256']
            chunks.add(tuple(result['blocks_1_MiB_sha256']))
    assert len(chunks)==1
    ab=read(e/'discard-pass.json');re=read(e/'recovery-pass.json')
    assert ab['processing'] is False and ab['images_before']==ab['images_before_inspection'] and ab['gate_marker']
    assert ab['committed_ids_after_error']==ab['inspection']['n_saved']==0 and ab['anchor_rechecked']['status']=='verified'
    assert ab['explicit_error'] in ('generation_failed','native_error') and 'Compute error' in str(ab['message'])
    assert 'unavailable after state discard' in ab['rejection_diagnostic'] and re['new_epoch']!=ab['epoch']
    retry=root/re['retry'];rest=root/re['restore1024']
    qr=read(retry/'request.json');assert qr['prompt_sha256']==ab['failed_request_sha256']==idhash(combined[:895])
    assert qr['restore']['n_restored']==639 and qr['reply']['timings']['prompt_n']==256
    assert sum(v.startswith('complete U 639 ') for v in (retry/'native.log').read_text().splitlines())==1
    same(retry,first,row_names+layer_names)
    assert read(rest/'request.json')['restore']['n_restored']==1024 and read(rest/'request.json')['reply']['timings']['prompt_n']==7
    same(rest,quality/'A-live-after-1024',keys(rest,'row-'))
    t=timing(root);assert t==read(e/'timing-summary.json') and t['measured']==18
    route=read(e/'route-input.json')
    assert [list(struct.unpack('<768i',raw(first,'layer7-'+str(pos)+'.ids'))) for pos in (639,767)]==[route['first'],route['second']]
    tr=activities(root,e,plan,set(route['first']),set(route['second']))
    assert tr==read(e/'trace-summary.json')
    for label,case in tr['cases'].items():
        assert case['target']['copies']>0 and case['all_HtoD']['bytes']>case['target']['bytes']
        rq=e/read(e/'trace/file.json')['cases'][label]['case']
        assert sha(raw(rq,'row-894.f32'))==read(e/'trace/file.json')['cases'][label]['row_sha256']
    assert prep_report(root)==read(e/'prep-summary.json')
    if (e/'allocation-summary.json').exists():assert allocation_report(root)==read(e/'allocation-summary.json')
    assert all_sensors(root)==read(e/'sensors-summary.json')
    assert read(e/'before-inventory.json')==read(e/'after-inventory.json')
    def pins(name):
        return {(m['name'],m['sha'],m['position']) for c in read(e/name)['catalogs'] for m in c['marks'] if m['disk_backup_verified'] and m['ram_image_verified'] and m['resident_pages']==m['total_pages']}
    assert pins('before-pins.json')==pins('after-pins.json') and len(pins('after-pins.json'))==8
    f=read(e/'finish.json');assert f['api_health']=='ok' and f['disk_images']==14 and f['position']==98304 and f['return_from_first_start_s']<=3600 and not f['active_alerts']
    return dict(files=len(m),requests=requests,content_blobs=len(content),numeric_files=len(nr),timing_blocks=6,changed_future_words=changes,
                cases_per_mode=len(tests),true_retry_new_IDs=256,trace_requests=len(tr['labels']),CUPTI_rows=tr['rows'],source_CUPTI_upload_correlations=tr['joined_GGUF_uploads'],
                retained_ram_marks=8,retained_disk_images=14,restored_normal_api=f['api_health'])
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',nargs='?',type=Path,default=Path(__file__).resolve().parent)
    print(json.dumps(replay(p.parse_args().root.resolve()),ensure_ascii=False))
