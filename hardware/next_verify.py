"""Replay complete HtoD totals and full-bank attribution for the follow-up boundary."""
import gzip,struct
from constants import *
def run(root=None,write=True):
    e=root or E;d=e/'next';info=j(d/'file.json');cases=j(d/'cases.json');cap=j(d/'complete.json');counts={}
    raw=gzip.decompress((d/'activity.bin.gz').read_bytes())
    assert hashlib.sha256(raw).hexdigest()==info['raw_sha256'] and len(raw)==64*cap['rows'] and not any(cap[k] for k in ('errors','overflow','dropped','dropped_before','unexpected'))
    tr=[(r[8],r[9],r[10]) for r in struct.iter_unpack('<8I4Q',raw) if r[0]==cap['types']['copy'] and r[1]==1]
    for label,c in cases.items():
        dest=e/c['work'];q=j(dest/'request.json');ops=[(a,b,n) for a,b,n in tr if q['request_ns']<=a<=b<=q['return_ns']]
        fb=[]
        for row in (dest/'fallback.tsv').read_text().splitlines():
            ts,name,size,head,nop=row.split();fb.append(dict(source=name,bytes=int(size),split_head=head,split_nodes=int(nop)))
        large=[dict(bytes=n,ms=(b-a)/1e6) for a,b,n in ops if n>100_000_000]
        assert sorted(v['bytes'] for v in fb)==sorted(v['bytes'] for v in large)
        counts[label]=dict(HtoD_bytes=sum(n for a,b,n in ops),large=large,fallback=fb,native_ms=q['reply']['timings']['prompt_ms'],sampled=q['reply']['sampled'],row_SHA256=c['default_logits'])
        assert c['default_logits']==hashlib.sha256((e/'trace/last-A.f32').read_bytes()).hexdigest() and c['equal_to_reference']
        assert q['reply']['timings']['cache_n']==639 and q['reply']['timings']['prompt_n']==256
    assert set(counts)=={'off','old','one-boundary'}
    if write:put(e/'next-recomputed.json',counts)
    return counts
if __name__=='__main__':print(run())
