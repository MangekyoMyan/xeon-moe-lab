"""Reconstruct the previous short prompt's remaining HtoD size distribution and elapsed wall time."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import statistics
import struct

ROW = struct.Struct('<8I4Q')

def read(path):
    return json.loads(path.read_bytes())

def phase_data(evidence, phase, labels):
    directory = evidence/phase
    capture = read(directory/'complete.json')
    receipt = read(directory/'file.json')
    raw = gzip.decompress((directory/'activity.bin.gz').read_bytes())
    assert hashlib.sha256(raw).hexdigest() == receipt['raw_sha256']
    assert len(raw) == ROW.size*capture['rows'] and not any(capture[k] for k in ('errors','overflow','dropped','dropped_before','unexpected'))
    types = capture['types']
    codes = {int(k) for k,v in read(evidence/'api-names.json')['names']['runtime'].items() if v.startswith('cudaMemcpyAsync_')}
    requests = [read(evidence/'trials'/receipt['run']/m/'request.json') for m in labels]
    starts = [r['request_ns'] for r in requests]
    intervals = [tuple(map(int,line.split()[:3])) for line in (directory/'uploads.tsv').read_text().splitlines()]
    events = [v[0] for v in intervals]
    ids = {}
    for kind, cb, _, _, _, corr, tid, _, a,b,status,_ in ROW.iter_unpack(raw):
        if kind != types['runtime'] or cb not in codes or status:continue
        i = bisect_right(events,a)-1
        if i>=0 and b<=intervals[i][1]:
            assert tid==intervals[i][2] and corr not in ids
            ids[corr]=i
    assert len(ids)==len(intervals)
    copy = [defaultdict(list) for _ in labels]
    all_device = [[] for _ in labels]
    number_linked = 0
    for kind, cb, dev, _, _, corr, other, mem, a,b,n,_ in ROW.iter_unpack(raw):
        if kind not in (types['kernel'],types['memset'],types['copy'],types['peer']):continue
        i=bisect_right(starts,a)-1
        if i<0 or b>requests[i]['return_ns']:continue
        all_device[i].append((a,b))
        if kind==types['copy'] and cb==1:
            if corr in ids or other in ids:
                number_linked+=1
            else:
                copy[i][(n,mem,dev)].append(b-a)
    assert number_linked==len(intervals)
    out={}; stats={}
    for i,label in enumerate(labels):
        durations=copy[i];q=requests[i];spans=sorted(all_device[i])
        busy=0;edge=spans[0][0]
        for a,b in spans:
            busy+=max(0,b-max(a,edge));edge=max(edge,b)
        first=spans[0][0];last=edge
        parts=[first-q['request_ns'],busy,last-first-busy,q['return_ns']-last]
        assert sum(parts)==q['return_ns']-q['request_ns']
        stats[label]={'other_bytes':sum(k[0]*len(v) for k,v in durations.items()),'other_copies':sum(map(len,durations.values())),'other_ms':sum(map(sum,durations.values()))/1e6,
                      'request_wall_ms':sum(parts)/1e6,'before_first_activity_ms':parts[0]/1e6,'activity_union_ms':parts[1]/1e6,'idle_between_activities_ms':parts[2]/1e6,'after_last_activity_ms':parts[3]/1e6}
        out[label]=durations
    return stats,out

def analyze(evidence):
    initial,_=phase_data(evidence,'trace',('A','S','U'))
    follow,af=phase_data(evidence,'next',('off','old','one-boundary'))
    raw_a=af['off'];raw_b=af['one-boundary']
    def by_size(table):
        out=defaultdict(list)
        for (n,mem,dev),durations in table.items():
            assert dev==0
            out[n].extend(durations)
        return out
    a=by_size(raw_a);b=by_size(raw_b)
    assert {k:len(v) for k,v in a.items()}=={k:len(v) for k,v in b.items()}
    kind_changes=[]
    for key in sorted(set(raw_a)|set(raw_b)):
        x,y=raw_a.get(key,[]),raw_b.get(key,[])
        if len(x)!=len(y):
            n,mem,dev=key
            kind_changes.append(dict(bytes=n,src_kind=mem>>16,dst_kind=mem&65535,device=dev,A=len(x),U=len(y),A_ns=sum(x),U_ns=sum(y)))
    buckets=defaultdict(lambda:dict(copies=0,bytes=0,delta_ns=0))
    sizes=[]
    for n in sorted(a):
        tag='<1 MiB' if n<2**20 else ('1–8 MiB' if n<8*2**20 else ('8–32 MiB' if n<32*2**20 else '>=32 MiB'))
        x,y=a[n],b[n];row=buckets[tag];diff=sum(y)-sum(x)
        row['copies']+=len(x);row['bytes']+=len(x)*n;row['delta_ns']+=diff
        sizes.append(dict(size=n,n=len(x),delta_ms=diff/1e6,median_A_us=statistics.median(x)/1e3,median_U_us=statistics.median(y)/1e3))
    assert sum(v['delta_ns'] for v in buckets.values())==81367100
    out=dict(initial=initial,followup=follow,other_size_histogram_match=True,kind_changes=kind_changes,distinct_sizes=len(a),bytes_time_buckets=buckets,
             sizes=sorted(sizes,key=lambda x:-abs(x['delta_ms'])))
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle',type=Path,help='Directory containing the pinned e8fa3d1 MANIFEST.json and evidence directory')
    parser.add_argument('--review',type=Path,help='Optional JSON output of the independent review audit to check')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    manifest=(args.bundle/'MANIFEST.json').read_bytes()
    if hashlib.sha256(manifest).hexdigest()!='de9c0c3ee06835db3a322d5f886523195824816769269c8fe9e6cb1e5142b9e8':
        raise ValueError('Expected the e8fa3d1 data package')
    out=analyze(args.bundle/'evidence')
    if args.review:
        ref=read(args.review)
        for phase,modes in [('initial_trace',out['initial']),('followup_trace',out['followup'])]:
            for m,s in modes.items():
                x=ref[phase]['cases'][m]
                assert abs(s['activity_union_ms']-x['GPU_activity_union_ms'])<1e-7
                assert abs(s['other_ms']-(x['HtoD_union_ms']-x['L7_HtoD_ms']))<1e-7
    raw=json.dumps(out,indent=2,allow_nan=False)+'\n'
    if args.output:
        args.output.write_text(raw)
    else:
        print(raw,end='')

if __name__=='__main__':main()
