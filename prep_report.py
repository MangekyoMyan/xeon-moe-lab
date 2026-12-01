"""Locate the pair's host-side preparation around the observed CUDA API intervals."""
import gzip,json,struct
from bisect import bisect_right
from pathlib import Path
ROW=struct.Struct('<8I4Q')
def j(p):return json.loads(p.read_bytes())
def union(spans):
    last=total=0
    for a,b in sorted(spans):
        total+=max(0,b-max(a,last));last=max(last,b)
    return total
def report(root):
    e=root/'evidence';d=e/'trace';info=j(d/'file.json');cap=j(d/'complete.json');api=j(e/'api-names.json')['names']
    kinds={cap['types'][t]:t for t in ('runtime','driver')}
    labels=info['labels'];reqs=[j(e/info['cases'][label]['case']/'request.json') for label in labels]
    starts=[q['request_ns'] for q in reqs]
    phases=[x.split() for x in (d/'host-phases.tsv').read_text().splitlines()]
    windows=[]
    for label,q in zip(labels,reqs):
        own=[r for r in phases if q['request_ns']<=int(r[0])<=q['return_ns']]
        native=next(r for r in own if r[4]=='native_process')
        apps=[r for r in own if r[4]=='apply' and int(r[5])>=0]
        sets=[r for r in own if r[4]=='set_inputs' and int(r[5])>=0]
        assert [int(r[5]) for r in apps]==[639,767] and [int(r[5]) for r in sets]==[639,767]
        extra={}
        lo=int(native[6]);hi=int(apps[0][6])
        path=e/info['cases'][label]['case']/'native.log'
        logs=[r.split() for r in path.read_text().splitlines() if r.startswith('complete ')] if path.exists() else []
        if q['mode']!='A':
            assert len(logs)==1
            _,_,_,p0,prepared,allocated,first_upload,done,*_=logs[0]
            p0,prepared,allocated,first_upload,done=map(int,(p0,prepared,allocated,first_upload,done))
            assert lo<=p0<=hi and int(sets[1][7])<=prepared<=allocated<=first_upload<=done
            extra=dict(pair_entry_to_first_apply_ms=(hi-p0)/1e6,
                       last_set_input_to_combined_prepared_ms=(prepared-int(sets[1][7]))/1e6,
                       combined_prepare_ms=(prepared-p0)/1e6,combined_allocation_with_checks_ms=(allocated-prepared)/1e6)
        else:p0=lo
        windows.append((lo,p0,hi,int(native[3]),extra))
    observed={k:[] for k in labels}
    with gzip.open(d/'activity.bin.gz','rb') as f:
        for k,cb,dev,ctx,stream,corr,pid,tid,a,b,status,_ in ROW.iter_unpack(f.read()):
            if k not in kinds:continue
            i=bisect_right(starts,a)-1
            if i<0:continue
            lo,p0,hi,target,_=windows[i]
            if lo<=a<=b<=hi and tid==target:
                observed[labels[i]].append((a,b,api[kinds[k]].get(str(cb),str(cb))))
    out={}
    for label,(lo,p0,hi,tid,extra) in zip(labels,windows):
        events=sorted(observed[label]);inside=[x for x in events if p0<=x[0]]
        out[label]=dict(native_entry_to_first_apply_ms=(hi-lo)/1e6,**extra,
             before_apply_CUDA_API_ms=union([(a,b) for a,b,name in events])/1e6,
             after_pair_or_native_entry_CUDA_sync_ms=union([(a,b) for a,b,name in inside if 'Synchronize' in name])/1e6,
             first_after_pair_or_native_entry_ms=(inside[0][0]-p0)/1e6 if inside else None,
             CUDA_calls=[dict(api=name,start_after_entry_ms=(a-lo)/1e6,duration_ms=(b-a)/1e6) for a,b,name in events])
    return out
if __name__=='__main__':
    import sys
    r=Path(sys.argv[1]).resolve();v=report(r);(r/'evidence/prep-summary.json').write_text(json.dumps(v,indent=2)+'\n')
    print({k:[round(x['native_entry_to_first_apply_ms'],3),round(x['before_apply_CUDA_API_ms'],3),x['first_after_pair_or_native_entry_ms']] for k,x in v.items()})
