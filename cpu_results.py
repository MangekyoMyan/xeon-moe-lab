"""Recompute process-grouped medians from the Xeon CPU-only screen."""
import json,statistics
from pathlib import Path
R=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def med(v):return statistics.median(v)
def summarize(root):
    e=root/'evidence';source=read(e/'cpu-interleaved.json');base=read(e/'cpu-screen.json')
    assert base['inventory']['weight_payload_allocated'] is False and base['inventory']['devices']==0
    limit=32*base['inventory']['loaded_descriptors']
    assert limit==source['limit']==base['inventory']['limit'] and limit>128*40
    out={};per={}
    for ins in (False,True):
        for mode in ('fresh','reset'):
            label=('sections' if ins else 'unmodified')+'-'+mode
            batches=[b for b in source['cases'] if b['detailed']==ins and b['mode']==mode]
            assert len(batches)==4
            sums={};procs=[]
            for phase,reps in [('first',[0]),('subsequent',list(range(1,12)))]:
                values={}
                main='construct' if mode=='fresh' or phase=='first' else 'reset'
                for kind in (main,'destroy','logical_state','resize_bytes','ggml_init_and_replace','empty_graph'):
                    totals=[]
                    for b in batches:
                        local=[]
                        for i in reps:
                            rows=sorted([r for r in b['rows'] if r['rep']==i and r['op']==kind],key=lambda x:x['slot'])
                            if not rows:continue
                            assert [r['limit'] for r in rows]==[limit,limit,2*limit] and all(r['bytes']==r['capacity'] for r in rows)
                            local.append({k:sum(r[k] for r in rows) for k in ('wall_ns','cpu_ns','minor','major','bytes')})
                        if kind==main and phase=='subsequent':procs.append(med([r['wall_ns']/1e6 for r in local]))
                        totals+=local
                    if totals:
                        values[kind]={k:med([z[k] for z in totals]) for k in totals[0]}|{'n':len(totals),'min_wall_ms':min(z['wall_ns'] for z in totals)/1e6,'max_wall_ms':max(z['wall_ns'] for z in totals)/1e6}
                sums[phase]=values
            out[label]=sums;per[label]=procs
    rr=read(e/'cpu-residency.json')['runs'];assert len(rr)==4
    for r in rr:
        assert all((x['cpu'],x['mempolicy'],x['nodemask'],x['thp_disabled'])==(0,3,3,1) for x in r.values())
        assert r['after_reset']['resident_buffer_pages']==r['after_reset']['buffer_pages'] and r['after_destroy']['size_B']==0
    resident=dict(anon_delta_after_construct_B=med([r['after_construct']['anon_B']-r['before']['anon_B'] for r in rr]),
                  anon_delta_when_reset_B=med([r['after_reset']['anon_B']-r['before']['anon_B'] for r in rr]),
                  anon_delta_after_destroy_B=med([r['after_destroy']['anon_B']-r['before']['anon_B'] for r in rr]),
                  rss_delta_when_reset_B=med([r['after_reset']['rss_B']-r['before']['rss_B'] for r in rr]),
                  checks=4)
    return dict(inventory=base['inventory'],interleave=out,process_medians_ms=per,residency=resident,default_policy=base['summary'])
if __name__=='__main__':
    v=summarize(R);(R/'evidence/results.json').write_text(json.dumps(v,indent=2)+'\n')
