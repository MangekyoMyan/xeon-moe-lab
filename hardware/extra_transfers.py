"""Locate untargeted HtoD increases in the full model from the already recorded activity timeline."""
from constants import *
import collections,gzip,struct,bisect
def analyze():
    d=E/'trace';info=j(d/'file.json');tt=j(d/'complete.json')['types'];names=j(d/'names.json')
    modes={m:j(E/'trials'/info['run']/m/'request.json') for m in 'ASU'}
    uploads={m:[] for m in modes};kernels={m:[] for m in modes}
    with gzip.open(d/'activity.bin.gz','rb') as f:
        for r in struct.iter_unpack('<8I4Q',f.read()):
            k,cb,device,ctx,stream,corr,ext,kind,a,b,val,off=r
            if k not in (tt['copy'],tt['kernel']):continue
            m=next((m for m,req in modes.items() if req['request_ns']<=a<=b<=req['return_ns']),None)
            if not m:continue
            if k==tt['copy'] and cb==1:uploads[m].append((a,b,val))
            elif k==tt['kernel']:kernels[m].append((a,b,names[cb]))
    for m in modes:uploads[m].sort();kernels[m].sort()
    hist={m:collections.Counter(r[2] for r in v) for m,v in uploads.items()}
    delta=[]
    for n in set(hist['A'])|set(hist['S']):
        k=hist['S'][n]-hist['A'][n]
        if k:delta.append(dict(size=n,count_difference=k,bytes_difference=n*k,A=hist['A'][n],S=hist['S'][n],U=hist['U'][n]))
    delta.sort(key=lambda x:-abs(x['bytes_difference']))
    timeline={}
    for m in modes:
        origin=modes[m]['request_ns'];k=kernels[m];ka=[x[0] for x in k];rows=[]
        for a,b,n in uploads[m]:
            if n>=100000000:
                left=bisect.bisect_left(ka,a);right=bisect.bisect_left(ka,b)
                rows.append(dict(start_after_ms=(a-origin)/1e6,duration_ms=(b-a)/1e6,bytes=n,previous_kernels=[x[2] for x in k[max(0,left-3):left]],following_kernels=[x[2] for x in k[right:right+3]]))
        timeline[m]=rows
    result=dict(A_S_size_delta=delta,large_copy_events=timeline,A_S_extra_bytes=sum(x['bytes_difference'] for x in delta),
                totals_per_arm={m:sum(k*v for k,v in h.items()) for m,h in hist.items()})
    if (E/'next-recomputed.json').is_file():
        full=j(E/'next-recomputed.json')['old']['fallback'][0]
        meta=j(PRIOR/'share/evidence/expert-metadata.json')['rows']
        width=next(row['bytes_per_expert'] for row in meta if row['layer']==8 and row['projection']=='gate')
        missing=[r for r in delta if r['count_difference']<0]
        assert all((r['size']-512)%width==0 for r in missing)
        experts=sum(-r['count_difference']*((r['size']-512)//width) for r in missing)
        ranges=sum(-r['count_difference'] for r in missing)
        result['bank_accounting']=dict(tensor=full['source'],stride=width,expert_count=experts,ranges=ranges,
            selected_bytes=experts*width+ranges*512,full_bytes=full['bytes'],
            evidence='difference in the full-run size histograms and one matched full-tensor fallback; assumes the same ranges elsewhere')
        assert result['A_S_extra_bytes']==full['bytes']-result['bank_accounting']['selected_bytes']
    put(E/'extra-transfers.json',result)
    print(delta[:15]);print({m:[(v['bytes'],round(v['start_after_ms'])) for v in vs] for m,vs in timeline.items()})
    return result
if __name__=='__main__':analyze()
