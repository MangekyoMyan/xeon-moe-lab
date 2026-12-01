"""Independently check the external review's extra conclusions on the earlier layer-7 experiment."""
from paired_metrics import *
import itertools
def verify():
    root=E/'previous-local';m=j(root/'trace/complete.json');k=m['types'];rr=j(root/'trace/trace-file.json')
    raw=gzip.decompress((root/'trace/activity.bin.gz').read_bytes())
    assert hashlib.sha256(raw).hexdigest()==rr['sha256'] and len(raw)==rr['bytes']==64*m['rows']
    rows0=list(ROW.iter_unpack(raw));trial=next(x for x in j(root/'trace/measurements.json') if x['mode']=='overlap')
    names=j(root/'previous-trace/evidence/api-names.json')['names']
    host=[r for r in rows0 if r[0] in (k['runtime'],k['driver']) and r[10]==0]
    def hostids(start,end,permitted):
        return {h[5] for h in host if start<=h[8]<=h[9]<=end and names['runtime' if h[0]==k['runtime'] else 'driver'].get(str(h[1])) in permitted}
    copies=hostids(trial['gate_copy_submit_begin'],trial['gate_copy_submit_end'],{'cudaMemcpyAsync_v3020'})
    submits=hostids(trial['shared_submit_begin'],trial['shared_submit_end'],{'cuLaunchKernel','cudaGraphLaunch_v10000','cudaLaunchKernel_v7000'})
    device=sorted((r for r in rows0 if r[0]==k['copy'] and r[1]==1 and (r[5] in copies or r[6] in copies)),key=lambda r:r[8])
    kern=union((r[8],r[9]) for r in rows0 if r[0]==k['kernel'] and r[5] in submits)
    intersections=[duration(overlap([(v[8],v[9])],kern)) for v in device]
    expected=j(E/'recomputed-local.json')['trace']['overlap']
    assert len(device)==85 and [i for i,v in enumerate(intersections) if v]==[0] and intersections[0]==expected['target_overlap_ns']==326366
    assert device[0][10]==3779072 and device[0][9]-device[0][8]==423421
    conf=j(root/'confirm/measurements.json');timing_results={}
    for f in ('native_vs_overlap','matched_order'):
        blocks=defaultdict(list)
        for v in conf:
            if v['set']==f:blocks[v['block']].append(v)
        dif=[];gate=[]
        for seq in blocks.values():
            a,b=(seq[1:3],seq[::3]) if seq[0]['reversed'] else (seq[::3],seq[1:3])
            dif.append(mean(x['wall_ms'] for x in a)-mean(x['wall_ms'] for x in b))
            gate.append(mean(x['gate_copy_bracket_ms'] for x in a)-mean(x['gate_copy_bracket_ms'] for x in b))
        old=j(E/'recomputed-local.json')['confirm'][f]
        assert old['median_ms']==median(dif) and old['mean_ms']==mean(dif) and old['gate_event_median_ms']==median(gate)
        timing_results[f]=dict(median_ms=median(dif),mean_ms=mean(dif),candidate_gate_bracket_longer=sum(v<0 for v in gate),gate_bracket_saved_median_ms=median(gate))
    routes=j(E/'group0/routes.json')['ordered'];t=[Counter(ids) for ids in routes]
    before=sum(sum(v==1 for v in counts.values()) for counts in t)
    after=sum(sum(v==1 for v in (t[i]+t[i+1]).values()) for i in (0,2,4,6))
    assert before==j(E/'recomputed-routes.json')['singleton_instances']==238 and after==134
    return dict(previous_overlapping_gate_records=1,previous_gate_records=85,previous_first_copy_bytes=device[0][10],
                previous_first_copy_ns=device[0][9]-device[0][8],previous_shared_overlap_ns=intersections[0],
                timing=timing_results,singleton_instances_full_eight=before,singleton_instances_after_pairing=after)
if __name__=='__main__':put(E/'previous-independent.json',verify())
