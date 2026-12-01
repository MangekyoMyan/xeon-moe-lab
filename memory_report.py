"""CUPTI DEVICE allocation high-water in the actually armed interval, independent of NVML."""
from pathlib import Path
from collections import Counter
import gzip,hashlib,json,struct
ROW=struct.Struct('<8I4Q')
def load(p):return json.loads(p.read_bytes())
def report(root):
    e=root/'evidence';d=e/'allocations';info=load(d/'file.json');meta=load(d/'complete.json')
    raw=gzip.decompress((d/'activity.bin.gz').read_bytes())
    assert hashlib.sha256(raw).hexdigest()==info['raw_sha256'] and len(raw)==meta['rows']*64 and meta['errors']==meta['dropped']==meta['overflow']==0
    rows=[]
    for k,typ,device,ctx,stream,corr,kind,_,time,end,size,ident in ROW.iter_unpack(raw):
        assert k==meta['types']['memory'] and time==end
        if kind==3:rows.append((time,typ,device,ctx,ident,size))
    rows.sort(key=lambda x:x[0])
    # A release without an observed allocation belongs to memory already live at capture start.
    # Its size is known, but other allocations predating arming may have no event in the interval.
    preexisting={};live={};timeline=[];counts=Counter();start=meta['armed'];stop=meta['stop']
    for at,typ,dev,ctx,ident,size in rows:
        key=(dev,ctx,ident);assert size>0 and ident and typ in (1,2)
        counts[typ]+=1
        if typ==1:
            assert key not in live;live[key]=size
        elif key not in live:
            assert key not in preexisting;preexisting[key]=size
        else:
            assert live.pop(key)==size
    live=preexisting.copy();current=sum(live.values());timeline=[(min([start]+[r[0] for r in rows]),current)]
    for at,typ,dev,ctx,ident,size in rows:
        key=(dev,ctx,ident)
        if typ==1:assert key not in live;live[key]=size;current+=size
        else:assert live.pop(key)==size;current-=size
        assert current>=0;timeline.append((at,current))
    previous=start;items={}
    def level(t):return next((v for a,v in reversed(timeline) if a<=t),timeline[0][1])
    for q in info['checkpoints']:
        t=q['ns']
        assert previous<=t
        peak=max([level(previous)]+[v for a,v in timeline if previous<a<=t])
        items[q['label']]=dict(at_ns=t,tracked_live_bytes=level(t),since_previous_peak_bytes=peak)
        previous=t
    high=max(v for a,v in timeline if a<=stop)
    return dict(memory_records=meta['rows'],device_alloc=counts[1],device_release=counts[2],
                preexisting_known_from_later_release_bytes=sum(preexisting.values()),live_at_end_B=current,
                tracked_high_water_B=high,checkpoints=items,armed_ns=start,end_ns=stop,
                observed_interval=info['scope'],dropped=meta['dropped'])
if __name__=='__main__':
    import sys
    r=Path(sys.argv[1]).resolve();x=report(r);(r/'evidence/allocation-summary.json').write_text(json.dumps(x,indent=2)+'\n')
    print(x['device_alloc'],x['device_release'],x['tracked_high_water_B'])
