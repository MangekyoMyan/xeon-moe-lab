"""Rebuild stream-independent GPU occupancy and host/API/event joins from CUPTI activity records."""
from collections import Counter,defaultdict
from array import array
import gzip
import hashlib
import heapq
import itertools
import json
from pathlib import Path
import struct

BASE=Path(__file__).resolve().parent
E=BASE/"evidence"
ROW=struct.Struct("<8I4Q")
U32=2**32-1
COPY_NAMES={0:"unknown",1:"HtoD",2:"DtoH",3:"HtoA",4:"AtoH",5:"AtoA",6:"AtoD",7:"DtoA",8:"DtoD",9:"HtoH",10:"PtoP"}
def read(p):return json.loads(p.read_bytes())
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+"\n")
def digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def records():
    with gzip.open(E/"activity.bin.gz","rb") as f:
        while b:=f.read(ROW.size*16384):
            yield from ROW.iter_unpack(b)
def union(values):
    combined=[]
    for start,end in sorted(values):
        if end<=start:continue
        if combined and start<=combined[-1][1]:
            if end>combined[-1][1]:combined[-1]=(combined[-1][0],end)
        else:combined.append((start,end))
    return combined
def intersection(a,b):
    i=j=0;found=[]
    while i<len(a) and j<len(b):
        l=max(a[i][0],b[j][0]);h=min(a[i][1],b[j][1])
        if l<h:found.append((l,h))
        if a[i][1]<=b[j][1]:i+=1
        else:j+=1
    return found
def complement(a,lo,hi):
    cursor=lo;out=[]
    for start,end in a:
        if start>cursor:out.append((cursor,start))
        cursor=max(end,cursor)
    if cursor<hi:out.append((cursor,hi))
    return out
def length(rows):return sum(b-a for a,b in rows)
def partition(kernels,copies,lo,hi):
    covered=union([*kernels,*copies])
    return {"kernel_only":intersection(kernels,complement(copies,lo,hi)),
            "copy_only":intersection(copies,complement(kernels,lo,hi)),
            "both":intersection(kernels,copies), "neither":complement(covered,lo,hi)}
def clip(a,b,lo,hi):return max(a,lo),min(b,hi)
def distribution(values):
    if not values:return None
    seq=sorted(values)
    middle=len(seq)//2
    return dict(count=len(seq),min=seq[0],median=(seq[(len(seq)-1)//2]+seq[middle])/2,max=seq[-1])
def sweep_check(kernels,copies,lo,hi):
    # Check the raw intervals independently using sorted endpoints, keeping only four clocks in the merge.
    def edges(rows,column,dimension,delta):
        for clock in sorted(x[column] for x in rows):
            yield clock,dimension,delta
    sorted_events=heapq.merge(edges(kernels,0,0,1),edges(kernels,1,0,-1),
                              edges(copies,0,1,1),edges(copies,1,1,-1),[(lo,0,0),(hi,0,0)])
    counts=[0,0];last=lo;times=dict(kernel_only=0,copy_only=0,both=0,neither=0)
    for edge,group in itertools.groupby(sorted_events,key=lambda x:x[0]):
        key=("both" if counts[1] else "kernel_only") if counts[0] else ("copy_only" if counts[1] else "neither")
        times[key]+=edge-last;last=edge
        for _,kind,delta in group:counts[kind]+=delta
        assert min(counts)>=0
    assert counts==[0,0] and last==hi
    return times

class HostApiIndex:
    """Map a CUPTI domain and 32-bit correlation ID to submissions without one Python object per call."""
    def __init__(self):
        self.pages={}
        self.duplicates=defaultdict(list)
    def add(self,kind,correlation,cbid,clock):
        key=(kind,correlation>>12);offset=correlation&4095
        if key not in self.pages:
            self.pages[key]=(array("Q",[0])*4096,array("I",[0])*4096)
        starts,ids=self.pages[key]
        if starts[offset]:self.duplicates[kind,correlation].append((cbid,clock))
        else:starts[offset]=clock;ids[offset]=cbid
    def get(self,kind,correlation):
        page=self.pages.get((kind,correlation>>12));offset=correlation&4095
        if page is not None and page[0][offset]:
            yield page[1][offset],page[0][offset]
        yield from self.duplicates.get((kind,correlation),())
def gpu_summary():
    boundary=read(E/"trace-boundary.json");meta=read(E/"trace-complete.json")
    recordfile=read(E/"trace-file.json")
    with gzip.open(E/"activity.bin.gz","rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==recordfile["sha256"]
    assert digest(E/"activity.bin.gz")==recordfile["compressed_sha256"]
    lo,hi=boundary["lo"],boundary["hi"];span=hi-lo;types=meta["types"]
    assert meta["dropped"]==meta["errors"]==meta["overflow"]==0 and not meta["unexpected"]
    assert meta["armed"]<=lo<hi<=meta["stop"]
    names=read(E/"trace-names.json")
    api_names=read(E/"api-names.json")["names"]
    all_counts=Counter();scope=Counter();bad_time=Counter();clipped=Counter()
    ks=[];copies=[];memsets=[];name_intervals=defaultdict(list);direction_intervals=defaultdict(list)
    stream_k=defaultdict(list);stream_c=defaultdict(list);stream_bytes=defaultdict(Counter)
    amounts=Counter();partial_bytes=Counter();size_bytes=Counter();size_count=Counter()
    api_lookup=HostApiIndex();api_groups=defaultdict(list);api_counts=Counter();native_threads=set()
    event_index=defaultdict(list);event_records=Counter();sync_records=[]
    devices_used=set()
    host_sync=[];host_gpu_api=[];duration_cpu_api=Counter()
    pid=read(E/"open-trace.json")["ready"]["pid"]
    for row in records():
        kind,id_,dev,ctx,stream,corr,x1,x2,a,b,value,x64=row
        all_counts[kind]+=1
        if kind==types["event"]:
            event_index[ctx,id_,x64].append((stream,a,corr))
            event_records["available"]+=1
            if lo<=a<=hi:event_records["device_timestamp_in_span"]+=1
            elif not a:event_records["without_device_timestamp"]+=1
            continue
        is_api=kind in (types["driver"],types["runtime"],types["internal"])
        if is_api and corr and x1==pid and a and b>=a:
            api_lookup.add(kind,corr,id_,a)
        if not a or not b or b<a:
            bad_time[kind]+=1;continue
        if b<=lo or a>=hi:continue
        scope[kind]+=1
        fully_inside=lo<=a and b<=hi
        if not fully_inside:clipped[kind]+=1
        start,end=clip(a,b,lo,hi)
        interval=(start,end)
        if kind in (types["kernel"],types["copy"],types["peer"],types["memset"]):devices_used.add((dev,ctx))
        key=f"d{dev}.c{ctx}.s{stream}"
        if kind==types["kernel"]:
            assert 0<=id_<len(names);ks.append(interval);stream_k[key].append(interval);name_intervals[names[id_]].append(interval)
        elif kind in (types["copy"],types["peer"]):
            direction=COPY_NAMES.get(id_,f"kind-{id_}")
            copies.append(interval);stream_c[key].append(interval);direction_intervals[direction].append(interval)
            if fully_inside:
                amounts[direction]+=value;stream_bytes[key][direction]+=value;size_bytes[direction,value]+=value;size_count[direction,value]+=1
            else:partial_bytes[direction]+=value
        elif kind==types["memset"]:memsets.append(interval)
        elif is_api:
            domain="runtime" if kind==types["runtime"] else ("driver" if kind==types["driver"] else "internal")
            api=api_names.get(domain,{}).get(str(id_),f"CBID-{id_}")
            label=domain+"/"+api
            api_groups[label].append(interval);api_counts[label]+=1;duration_cpu_api[label]+=end-start
            native_threads.add((x1,x2))
            if x1==pid:
                host_gpu_api.append(interval)
                if "Synchronize" in api:host_sync.append(interval)
        elif kind==types["sync"]:
            sync_records.append((id_,ctx,stream,corr,x1,x64,a,b,value))
    assert sum(all_counts.values())==meta["rows"]==recordfile["bytes"]//ROW.size and meta["rows"]*ROW.size==recordfile["bytes"]
    assert ks and copies and api_lookup.pages and len(devices_used)==1
    assert all(not bad_time[k] for k in (types["kernel"],types["copy"],types["peer"])),"unlocated device activity"
    k=union(ks);c=union(copies);p=partition(k,c,lo,hi);wall={key:length(x) for key,x in p.items()}
    assert sum(wall.values())==span and sweep_check(ks,copies,lo,hi)==wall
    breakdown={}
    for name,raw in direction_intervals.items():
        intervals=union(raw)
        breakdown[name]=dict(count=len(raw),complete_bytes=amounts[name],partial_record_full_bytes=partial_bytes[name],union_ns=length(intervals),
                             record_ns_sum=length(raw),with_kernel_ns=length(intersection(intervals,k)),
                             without_kernel_ns=length(intersection(intervals,p["copy_only"])))
    streams={}
    for key in sorted(set(stream_k)|set(stream_c)):
        sk=union(stream_k[key]);sc=union(stream_c[key])
        streams[key]=dict(kernels=len(stream_k[key]),copies=len(stream_c[key]),complete_bytes=dict(stream_bytes[key]),
                          kernel_union_ns=length(sk),copy_union_ns=length(sc),within_stream_overlap_ns=length(intersection(sk,sc)))
    # A direct CUDA API ID is evidence about its submission, not about why later work was scheduled.
    matches=defaultdict(Counter);lead=defaultdict(list);api_sources=defaultdict(Counter)
    for kind,id_,dev,ctx,sid,cid,x1,x2,a,b,_,_ in records():
        if kind not in (types["kernel"],types["copy"],types["peer"]) or b<=lo or a>=hi:continue
        category="kernel" if kind==types["kernel"] else COPY_NAMES.get(id_,f"kind-{id_}")
        rcid=x1 if kind==types["copy"] else 0
        queries=[(types["driver"],cid),(types["runtime"],rcid),(types["runtime"],cid),(types["internal"],cid)]
        found=set()
        for domain,ident in dict.fromkeys(queries):
            if not ident:continue
            d="runtime" if domain==types["runtime"] else ("driver" if domain==types["driver"] else "internal")
            for cb,begin in api_lookup.get(domain,ident):
                found.add((d,cb,begin))
        matches[category]["device_records"]+=1
        if not found:continue
        matches[category]["with_host_record"]+=1
        # Report domain-specific candidate IDs as a set, without summing nested API durations.
        for d,cb in {(d,cb) for d,cb,_ in found}:
            api_sources[category][d+"/"+api_names.get(d,{}).get(str(cb),f"CBID-{cb}")]+=1
        start=min(v[2] for v in found)
        lead[category].append(a-start)
    edge_counts=Counter();edge_streams=Counter()
    for typ,ctx,stream,corr,event_id,sync_id,a,b,res in sync_records:
        edge_counts[f"type_{typ}"]+=1
        if typ not in (1,2) or res:continue
        producers=event_index.get((ctx,event_id,sync_id),[])
        if len(producers)!=1:
            edge_counts["missing_or_ambiguous_event"]+=1;continue
        edge_counts["unique_event_matches"]+=1
        if typ==2:edge_streams[f"c{ctx}:s{producers[0][0]}->s{stream}"]+=1
    def best(counter,n=15):return dict(counter.most_common(n))
    kernel_list=sorted((dict(name=s,count=len(v),sum_ns=length(v),union_ns=length(union(v))) for s,v in name_intervals.items()),key=lambda r:-r["sum_ns"])
    sorted_apis=sorted((dict(name=s,count=api_counts[s],union_ns=length(union(v)),sum_ns=duration_cpu_api[s]) for s,v in api_groups.items()),key=lambda v:-v["union_ns"])
    largest=[dict(direction=d,bytes_per_record=b,records=size_count[d,b],total_bytes=n) for (d,b),n in size_bytes.most_common(20)]
    width=1000000000
    bins=[dict(offset_ns=a-lo,span_ns=min(hi-a,width),**dict.fromkeys(p,0)) for a in range(lo,hi,width)]
    for name,intervals in p.items():
        for a,b in intervals:
            while a<b:
                index=(a-lo)//width;stop=min(b,lo+(index+1)*width)
                bins[index][name]+=stop-a;a=stop
    assert all(sum(t[name] for name in p)==t["span_ns"] for t in bins)
    assert {name:sum(t[name] for t in bins) for name in p}==wall
    return dict(clock="CLOCK_MONOTONIC; native first input dispatch to return from existing llama_synchronize after final logits batch",
       span_ns=span,lo=lo,hi=hi,device_contexts=sorted([list(x) for x in devices_used]),activity_ns=wall,
       percentages={key:n*100/span for key,n in wall.items()},kernel_union_ns=length(k),copy_union_ns=length(c),
       kinds_in_span={str(key):val for key,val in sorted(scope.items())},all_kinds={str(key):val for key,val in sorted(all_counts.items())},
       partly_clipped={str(key):val for key,val in sorted(clipped.items())},invalid_timestamps={str(key):v for key,v in bad_time.items() if v},
       directions=breakdown,streams=streams,kernel_names_by_summed_duration=kernel_list,copy_sizes_by_bytes=largest,
       api_by_union=sorted_apis,host_explicit_sync_union_ns=length(union(host_sync)),
       host_explicit_sync_with_neither_ns=length(intersection(union(host_sync),p["neither"])),
       any_host_api_with_neither_ns=length(intersection(union(host_gpu_api),p["neither"])),
       memset_union_ns=length(union(memsets)),memset_with_neither_ns=length(intersection(union(memsets),p["neither"])),
       host_api_matches={name:dict(counts=dict(v),cpu_api_names=best(api_sources[name]),gpu_start_minus_earliest_matched_host_api_start_ns=distribution(lead[name]))
                         for name,v in matches.items()},CPU_api_pid_thread_count=len(native_threads),
       events=dict(event_records=event_records.copy(),syncs=edge_counts.copy(),wait_event_edges=edge_streams.copy()),
       longest_neither=sorted(((a-lo,b-a) for a,b in p["neither"]),key=lambda x:-x[1])[:10],one_second_bins=bins,
       native_call_counts=[v["count"] for v in boundary["calls"]],native_host_scheduler_submits=[len(v["scheduler_submits"]) for v in boundary["calls"]],
       dropped=meta["dropped"],capture_rows=meta["rows"],overflow=meta["overflow"])
