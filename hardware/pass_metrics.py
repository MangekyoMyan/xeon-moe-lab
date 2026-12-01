"""Matched full-model timing for one candidate pair in a 256-ID prompt extension."""
from constants import *
import statistics as stats,math,collections
def run():
    orders=j(E/'timing-order.json')
    sources=list((E/'trials').glob('timing-*/b*-*/request.json'))
    assert len(sources)==len(orders)*3
    def met(v):
        reply=v['reply'];return {'native_ms':reply['timings']['prompt_ms'],
            'wall_ms':(v['return_ns']-v['request_ns'])/1e6,
            'first_visible_ms':(reply['first_ns']-v['request_ns'])/1e6 if reply['first_ns'] else None}
    rows={p.parent.name:met(j(p)) for p in sources}
    groups={mode:[rows[f'b{i}-{mode}'] for i in range(len(orders))] for mode in 'ASU'}
    result={'blocks':len(orders),'orders':orders,'arms':{},'paired':{}}
    for m,rs in groups.items():
        result['arms'][m]={k:stats.median(x[k] for x in rs) if all(x[k] is not None for x in rs) else None for k in rs[0]}
    for first,second in ('AS','SU','AU'):
        pair={}
        for k in groups[first][0]:
            if any(x[k] is None for m in (first,second) for x in groups[m]):
                pair[k]=None;continue
            ds=[groups[first][i][k]-groups[second][i][k] for i in range(len(orders))]
            pair[k]={'median_saved':stats.median(ds),'positive':sum(d>0 for d in ds),'range':[min(ds),max(ds)],'block_differences':ds}
        result['paired'][first+'-'+second]=pair
    put(E/'timing-recomputed.json',result);return result
if __name__=='__main__':print(run())
