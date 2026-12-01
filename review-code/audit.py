#!/usr/bin/env python3
"""Independent, read-only CPU analysis of the ae43cf8 distributed evidence."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import gzip
import hashlib
from itertools import groupby, permutations
import json
import math
from pathlib import Path
from statistics import median
import struct

ROW = struct.Struct("<8I4Q")
MODES = "ASU"
PROJS = ("gate", "up", "down")


def check(condition, description):
    if not condition:
        raise ValueError(description)


def read(p):
    return json.loads(p.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def only(items):
    (item,) = items
    return item


def ids_sha(ids):
    return sha(struct.pack(f"<{len(ids)}i", *ids))


def run(e, prefix):
    return only((e/"trials").glob(prefix+"-*"))


def complete(folder):
    path = folder/"native.log"
    return [line.split() for line in path.read_text().splitlines() if line.startswith("complete ")] if path.exists() else []


def receipt(folder):
    return read(folder/"request.json")


def prompt_us(q):
    return int(round(q["reply"]["timings"]["prompt_ms"] * 1000))


def identity(e, folder, plan):
    r = read(e / (folder.name+"-ready.json"))
    libs = r["identity"]["arithmetic_libraries"]
    check((libs["libllama.so.0.8.0"], libs["libggml-base.so.0.28.0"]) == (plan["libllama"], plan["ggml_base"]),
          "candidate libraries differ")
    check(r["mode_switch_value"] == "1" and r["only_unix_socket"], "layer-8 switch/private socket")
    return r


def trial_fixture(q, ids, cache, one_output=False):
    t = q["reply"]["timings"]
    check((q["len"], t["cache_n"], t["prompt_n"]) == (len(ids), cache, len(ids)-cache) and
          (q["prompt_sha256"], q["suffix_sha256"]) == (ids_sha(ids), ids_sha(ids[cache:])), "token fixture")
    if one_output:
        r = q["reply"]
        check(q["restore"]["n_restored"] == cache and r["sampled"] == [987] and r["partial_stream_token_count"] ==
              r["sampled_count"] == 1 and q["request_ns"] <= r["engine_start_ns"] <= r["first_ns"] <= q["return_ns"],
              "stream, prompt restore or time")


def timing(e, plan, ids):
    folder = run(e,"timing"); launch = identity(e,folder,plan)
    check(not any(launch[k] for k in ("observed","extra_libraries","trace_requested","allocation_trace","quality_cancel_observer")) and
          launch["output_cap"] == 1, "timing instrumentation")
    q = {p.parent.name: read(p) for p in folder.glob("*/request.json")}
    order = sorted(q,key=lambda n:q[n]["request_ns"])
    expected = ["warm-"+m for m in plan["warmup_order"]] + [f"b{i}-{m}" for i,b in enumerate(plan["timing_orders"]) for m in b]
    check(order == expected and {tuple(b) for b in plan["timing_orders"]} == set(permutations(MODES)), "time order vs plan")
    check(all(q[x]["return_ns"] < q[y]["request_ns"] for x,y in zip(order,order[1:])), "overlapping requests")
    anchors = set()
    for name,v in q.items():
        trial_fixture(v,ids,639,True)
        check(len(complete(folder/name)) == int(v["mode"] != "A"), "pair dispatch")
        anchors.add((v["restore"]["filename"],v["restore"]["n_read"],v["restore"]["n_restored"]))
    anchor = only(anchors)
    origin = lambda v: (v["reply"]["first_ns"]-v["request_ns"])/1e6
    wall = lambda v: (v["return_ns"]-v["request_ns"])/1e6
    by = {}; blocks = []; paired = {}
    for m in MODES:
        vs = [q[f"b{i}-{m}"] for i in range(6)]
        by[m] = {"prefill_median_ms":median(prompt_us(v) for v in vs)/1000, "first_visible_median_ms":median(map(origin,vs)),
                 "client_wall_median_ms":median(map(wall,vs)), "median_tokens_per_second":median(256e6/prompt_us(v) for v in vs)}
        if m != "A":
            clocks = [only(complete(folder/f"b{i}-{m}")) for i in range(6)]
            for z in clocks:
                check(z[1:3] == [m,"639"] and list(map(int,z[3:8])) == sorted(map(int,z[3:8])), "native order")
            by[m]["pair_prepare_median_ms"] = median((int(z[4])-int(z[3]))/1e6 for z in clocks)
            by[m]["alloc_and_checks_median_ms"] = median((int(z[5])-int(z[4]))/1e6 for z in clocks)
    for i in range(6):
        us = {m:prompt_us(q[f"b{i}-{m}"]) for m in MODES}
        delta = {a+"-"+b:(us[a]-us[b])/1000 for a,b in ("AU","SU","AS")}
        blocks.append({"order":"".join(n[-1] for n in order if n.startswith(f"b{i}-")),
                       "prefill_ms":{m:v/1000 for m,v in us.items()},"paired_ms":delta})
    for a,b in ("AU","SU","AS"):
        key = a+"-"+b
        ds = [x["paired_ms"][key] for x in blocks]
        paired[key] = {"median_ms":median(ds),"mean_ms":sum(ds)/len(ds),"range_ms":[min(ds),max(ds)],
                       "wins_for_second":sum(x>0 for x in ds),
                       "median_pct_of_first":median(100*d/x["prefill_ms"][a] for d,x in zip(ds,blocks)),
                       "median_ms_by_earlier_mode":{m:median(d for d,x in zip(ds,blocks) if
                           x["order"].index(m)<x["order"].index(b if m==a else a)) for m in (a,b)},
                       "median_client_first_visible_difference_ms": median(origin(q[f"b{i}-{a}"])-origin(q[f"b{i}-{b}"]) for i in range(6))}
    sensors = [json.loads(line) for line in (e/"sensors.jsonl").read_bytes().splitlines()]
    obs = {m:[] for m in MODES}
    for name in order[3:]:
        x = q[name]; vs = [s for s in sensors if x["request_ns"] <= s["ns"] <= x["return_ns"]]
        check(vs and all(s["run"]==folder.name and s["pid"]==launch["pid"] for s in vs), "NVML process/window")
        obs[x["mode"]].extend(vs)
    rows = sum(obs.values(),[])
    ranges = {k:[min(s[k] for s in rows),max(s[k] for s in rows)] for k in
              ("device_used_B","device_free_B","sm_MHz","memory_MHz","gpu_C","power_mW","pcie_generation","pcie_width")}
    return {"pid":launch["pid"],"anchor":anchor,"prompt_sha256":ids_sha(ids),"suffix_sha256":ids_sha(ids[639:]),
            "hooks_loaded":launch["extra_libraries"],"measured_requests":18,"warmup_ms":{m:prompt_us(q["warm-"+m])/1000 for m in MODES},
            "blocks":blocks,"modes":by,"paired":paired,"NVML_samples_by_mode":{m:len(v) for m,v in obs.items()},
            "NVML_samples":len(rows),"device_ranges":ranges}


def numeric(bundle, plan, fixture):
    e=bundle/"evidence"; index=read(e/"numeric-index.json")
    blobs={p.stem:gzip.decompress(p.read_bytes()) for p in (bundle/"numeric").glob("*.gz")}
    check(all(sha(raw)==k for k,raw in blobs.items()) and set(blobs)=={v["sha256"] for v in index.values()}, "numeric blobs")
    arrays=defaultdict(dict); kinds=Counter();seen=set()
    for path,meta in index.items():
        folder,name=path.rsplit("/",1); h=meta["sha256"];raw=blobs[h];size=len(raw)
        token_ids=name.endswith(".ids");ffn=name.startswith("layer7-") and not token_ids
        check(size==meta["bytes"]==4*(768 if token_ids else 655360 if ffn else 129280),"numeric shape")
        if h not in seen:
            if token_ids:
                ids=struct.unpack("<768i",raw)
                check(min(ids)>=0 and max(ids)<384 and all(len(set(ids[i:i+6]))==6 for i in range(0,768,6)), "top-6")
            else:
                check(all(math.isfinite(v) for v, in struct.iter_unpack("<f",raw)), "finite output")
            seen.add(h)
        arrays[folder][name]=raw; kinds["IDs" if token_ids else "FFN" if ffn else "vocabulary"]+=1
    capture=lambda p:arrays[p.relative_to(e).as_posix()]
    qr=run(e,"quality"); identity(e,qr,plan)
    base=capture(qr/"A-q1"); change=capture(qr/"A-q2"); rows={f"row-{n}.f32" for n in (766,767,894,895)}
    layers={f"layer7-{n}.{s}" for n in (639,767) for s in ("ids","f32")}
    check(set(base)==rows|layers and capture(run(e,"stock")/"reference")=={k:base[k] for k in rows}, "stock rows")
    check(base==capture(qr/"A-repeat"),"A repeat")
    tests=[p.name[2:] for p in qr.glob("A-*") if p.name!="A-repeat"]
    for case in tests:
        ref=capture(qr/("A-"+case))
        check(ref and all(capture(qr/(m+"-"+case))==ref for m in "SU"), "case numeric equality "+case)
        for m in MODES:
            n=int(case[3:]) if case.startswith("len") else None
            expected=m!="A" and case not in ("inside","inside-suffix","live-after-1024") and (n is None or n>=256)
            check(len(complete(qr/(m+"-"+case)))==int(expected),"case pair count "+case)
    diffs={k:sum(x!=y for x,y in zip(struct.iter_unpack("<I",v),struct.iter_unpack("<I",change[k]))) for k,v in sorted(base.items())}
    for m in MODES:
        trial_fixture(receipt(qr/(m+"-q1")),fixture["prefix"]+fixture["suffix"][:256],639)
        trial_fixture(receipt(qr/(m+"-q2")),fixture["prefix"]+fixture["changed"][:256],639)
    route=[set(struct.unpack("<768i",base[f"layer7-{p}.ids"])) for p in (639,767)]
    fixed_files=[]
    for case,cache,processed in (("fixed",639,385),("inside",895,129)):
        for m in MODES:
            folder=qr/(m+"-"+case);v=receipt(folder); c=only(v["captures"])
            check((c["position"],c["event"]["processed"],c["event"]["cached"],v["restore"]["n_restored"])==
                  (1024,processed,cache,cache), "boundary receipt")
            fixed_files.append((c["size"],c["sha"]))
            if case=="inside":
                check([tuple(map(int,line.split()[1:3])) for line in (folder/"shadow.log").read_text().splitlines()]
                      ==[(895,129),(1024,127),(1151,1)],"split at save")
    saved=only(set(fixed_files));recover=run(e,"recovery");identity(e,recover,plan)
    restored=capture(recover/"restore1024");check(set(restored)=={"row-1030.f32","row-1031.f32"} and
              all(capture(qr/(m+"-live-after-1024"))==restored for m in MODES),"fresh vs live rows")
    retry=receipt(recover/"retry256");trial_fixture(retry,fixture["prefix"]+fixture["suffix"][:256],639)
    check(capture(recover/"retry256")==base and len(complete(recover/"retry256"))==1, "retry all observations")
    abort=read(e/"discard-pass.json");r=read(e/"recovery-pass.json")
    check(abort["failed_request_sha256"]==retry["prompt_sha256"] and r["new_epoch"]!=abort["epoch"]==r["prior_epoch"]
          and abort["inspection"]["n_saved"]==abort["committed_ids_after_error"]==0 and not abort["processing"] and
          abort["images_before"]==abort["images_before_inspection"] and abort["gate_marker"], "discard receipt")
    local=read(e/"local-image-bytes.json");files=[v for g in local["by_case"].values() for v in g.values()]
    check(len(files)==6 and all((v["bytes"],v["sha256"])==saved for v in files) and
          len({tuple(v["blocks_1_MiB_sha256"]) for v in files})==1 and local["all_six_byte_equal"],
          "recorded six-image hashes")
    diag=run(e,"trace")
    check(all(capture(diag/name).get("row-894.f32")==base["row-894.f32"] for name in plan["trace_order"]), "normal-output trace rows")
    return route,{"references":len(index),"unique_blobs":len(blobs),"types":dict(kinds),"cases_compared_per_mode":len(tests),
                  "changed_words_after_second_half_edit":diffs,"unique_routes":[len(s) for s in route],
                  "shared_routes":len(route[0]&route[1]),"union_routes":len(route[0]|route[1]),
                  "recorded_1024_images":{"size":saved[0],"sha256":saved[1],"separate_files_locally_checked":len(files),
                  "slot_files_in_public_input":len(list(bundle.rglob("*.slot")))},
                  "fresh_output_positions":[1030,1031],"retry_outputs_against_A":len(base),"retry_same_request":True}


def checked_activity(directory):
    meta=read(directory/"complete.json");file=read(directory/"file.json");payload=(directory/"activity.bin.gz").read_bytes()
    raw=gzip.decompress(payload)
    check(sha(payload)==file["compressed_sha256"] and sha(raw)==file["raw_sha256"] and len(raw)==meta["rows"]*ROW.size and
          meta["row_bytes"]==ROW.size and not any(meta[k] for k in ("errors","dropped_before","dropped","unexpected","overflow")),
          directory.name+" activity integrity")
    return meta,file,raw


def locator(intervals):
    check(all(a<=b for a,b in intervals) and all(i[1]<=j[0] for i,j in zip(intervals,intervals[1:])), "overlapping host windows")
    starts=[x[0] for x in intervals]
    def locate(a,b):
        i=bisect_right(starts,a)-1
        if i>=0 and b<=intervals[i][1]:return i
        return None
    return locate


def gaps_wall(intervals,q):
    s=sorted(intervals);first=edge=s[0][0];gaps=0
    for a,b in s:
        gaps+=max(0,a-edge);edge=max(b,edge)
    result={"before_first":first-q["request_ns"],"active_union":edge-first-gaps,"internal_gaps":gaps,"after_last":q["return_ns"]-edge}
    check(sum(result.values())==q["return_ns"]-q["request_ns"],"request wall partition")
    return result


def route_extents(ids,md):
    for _,g in groupby(enumerate(sorted(ids)), key=lambda p:p[1]-p[0]):
        group=[x for _,x in g];stride=md["stride"];lo=group[0]*stride
        yield lo,min(md["bytes"],(group[-1]+1)*stride+512)-lo


def allocations(e):
    meta,file,raw=checked_activity(e/"allocations");dev=[]
    for kind,op,device,ctx,_,_,mem,_,t,u,n,ptr in ROW.iter_unpack(raw):
        check(kind==meta["types"]["memory"] and t==u,"memory format")
        if mem==3:dev.append((t,op,(device,ctx,ptr),n))
    live={};peak=0;operations=Counter()
    for t,op,key,n in sorted(dev):
        operations[op]+=1
        if op==1:
            check(key not in live and n>0,"device allocation")
            live[key]=n
        else:
            check(live.pop(key)==n,"device release")
        peak=max(peak,sum(live.values()))
    return {"records":meta["rows"],"observed_device_allocations":operations[1],"observed_device_releases":operations[2],
            "observed_high_water_bytes":peak,"raw_sha256":file["raw_sha256"]}


def diagnostic(e,plan,route,ids):
    folder=run(e,"trace");launch=identity(e,folder,plan);d=e/"trace";meta,file,raw=checked_activity(d)
    check(file["thread_id"]=="linux-system" and read(d/"loaded.json")["clock"]=="CLOCK_MONOTONIC"
          and launch["trace_requested"] and launch["extra_libraries"],"diagnostic identity/clock")
    labels=file["labels"];qs=[receipt(folder/m) for m in labels]
    windows=[(q["request_ns"],q["return_ns"]) for q in qs];req=locator(windows)
    check(labels==plan["trace_order"],"diagnostic counterorder")
    prev=0
    for m in plan["warmup_order"]:
        q=receipt(folder/("warm-"+m));trial_fixture(q,ids,639,True)
        check(prev<q["request_ns"]<q["return_ns"]<windows[0][0],"diagnostic warmup");prev=q["return_ns"]
    for m,q in zip(labels,qs):
        trial_fixture(q,ids,639,True);check(q["mode"]==m[0],"diagnostic label")
    weights=read(e/"expert-headers.json")
    uploads=[];upwin=[]
    for line in (d/"uploads.tsv").read_text().splitlines():
        s,t,thread,layer,proj,off,n,shard,disk,buffer,stage=line.split()
        s,t,thread,layer,off,n,disk,buffer,stage=map(int,(s,t,thread,layer,off,n,disk,buffer,stage))
        md=weights[f"blk.{layer}.ffn_{proj}_exps.weight"];stride=md["stride"]
        check(md["bytes"]==384*stride and off%stride==0 and off+n<=md["bytes"] and off>=0 and n>0 and
              md["file"]==shard and md["offset"]+off==disk,"GGUF header/offset")
        uploads.append((thread,layer,proj,off,n,shard,disk,buffer,stage));upwin.append((s,t))
    up_at=locator(upwin)
    ops=[];opwin=[];sub_by_id={};opthreads=[];by_proj=defaultdict(list)
    for line in (d/"consumers.tsv").read_text().splitlines():
        a,b,tid,call,ly,p,buf,stage=line.split()
        a,b,tid,call,ly,buf,stage=map(int,(a,b,tid,call,ly,buf,stage))
        if call not in sub_by_id:
            sub_by_id[call]=len(opwin);opwin.append((a,b));opthreads.append(tid)
        oi=sub_by_id[call]
        check(opwin[oi]==(a,b) and opthreads[oi]==tid,"graph id reuse")
        idx=req(a,b);check(idx is not None,"consumer window")
        by_proj[idx,ly,p].append((oi,buf,stage))
        ops.append((idx,oi,ly,p))
    op_at=locator(opwin)
    phases=defaultdict(list);work=defaultdict(list)
    for line in (d/"host-phases.tsv").read_text().splitlines():
        call,mode,rc,tid,name,pos,a,b=line.split()
        call,rc,tid,pos,a,b=map(int,(call,rc,tid,pos,a,b))
        i=req(a,b);check(i is not None and req(call,call)==i and mode==qs[i]["mode"] and rc==0,"native phase")
        phases[i].append((name,pos,a,b,tid))
    for line in (d/"workspace.tsv").read_text().splitlines():
        a,b,rc,gpu,n,cpu,ncpu=line.split();a,b,n,ncpu=map(int,(a,b,n,ncpu))
        i=req(a,b);check(i is not None and rc=="0" and (gpu,cpu)==("CUDA0","CPU"),"workspace window")
        work[i].append((a,b,n,ncpu))
    early_windows=[];early_tid=[]
    for i,ph in enumerate(phases[k] for k in range(len(labels))):
        native=only(z for z in ph if z[0]=="native_process")
        applies=sorted((z for z in ph if z[0]=="apply" and z[1]>=0),key=lambda z:z[2])
        check([x[1] for x in applies]==[639,767],"apply two groups")
        early_windows.append((native[2],applies[0][2]));early_tid.append(native[4])
    early_at=locator(early_windows);early_calls=defaultdict(list)
    ids_api=read(e/"api-names.json")["names"];ty=meta["types"]
    qualified={ty[k]:{int(cb):s for cb,s in ids_api[k].items()} for k in ("runtime","driver")}
    memcpy={cb for cb,s in qualified[ty["runtime"]].items() if s.startswith("cudaMemcpyAsync_")}
    launch_ids={key:{cb for cb,s in v.items() if "LaunchKernel" in s or "GraphLaunch" in s} for key,v in qualified.items()}
    by_corr={};by_upload=set();which_cons={}
    for kind,cb,_,_,_,corr,pid,tid,a,b,status,_ in ROW.iter_unpack(raw):
        if kind not in qualified:continue
        i=early_at(a,b)
        if i is not None and tid==early_tid[i] and pid==launch["pid"]:
            early_calls[i].append((a,b))
        if status:continue
        if kind==ty["runtime"] and cb in memcpy:
            ui=up_at(a,b)
            if ui is not None:
                check((pid,tid)==(launch["pid"],uploads[ui][0]) and corr not in by_corr and ui not in by_upload,
                      "one runtime API per GGUF upload on matching Linux thread/PID")
                by_corr[corr]=ui;by_upload.add(ui)
        if cb in launch_ids[kind]:
            oi=op_at(a,b)
            if oi is not None:
                check((pid,tid)==(launch["pid"],opthreads[oi]) and which_cons.get(corr,oi)==oi,"graph submission Linux thread/PID")
                which_cons[corr]=oi
    check(len(by_upload)==len(uploads),"host upload CUDA API coverage")
    gpu=defaultdict(list);h2d=defaultdict(list);directions=defaultdict(Counter);kernels=Counter()
    kernel_span={};joined={};device_kinds={ty[k] for k in ("kernel","peer","copy","memset")}
    for kind,cb,dev,_,stream,corr,associated,mem,a,b,n,_ in ROW.iter_unpack(raw):
        if kind not in device_kinds:continue
        i=req(a,b)
        if i is None:
            check(not any(a<r and b>l for l,r in windows),"device activity crosses request boundary")
            continue
        gpu[i].append((a,b))
        if kind==ty["kernel"]:
            kernels[i]+=1
            if corr in which_cons:
                oi=which_cons[corr]
                if oi not in kernel_span:kernel_span[oi]=[a,b,{stream}]
                else:
                    k=kernel_span[oi];k[0]=min(k[0],a);k[1]=max(k[1],b);k[2].add(stream)
        if kind!=ty["copy"]:continue
        directions[i][cb]+=n
        if cb!=1:continue
        matches={by_corr[c] for c in (corr,associated) if c in by_corr}
        ui=only(matches) if matches else None
        if ui is not None:
            check(ui not in joined and dev==0 and (mem & 65535)==3 and (mem>>16) in (1,2) and n==uploads[ui][4] and
                  req(*upwin[ui])==i,"same-request HtoD size/kind and unique GPU correlation")
            joined[ui]=(a,b,stream)
        h2d[i].append((a,b,n,ui,mem))
    check(len(joined)==len(uploads) and len(kernel_span)==len(opwin),"device correlation coverage")
    exact=defaultdict(dict);l7=defaultdict(list);target_order=defaultdict(list)
    for ui,upload in enumerate(uploads):
        tid,layer,p,off,n,shard,disk,buf,stage=upload
        s,t=upwin[ui];i=req(s,t);a,b,stream=joined[ui]
        candidates=by_proj[i,layer,p];check(len(candidates)==2,"two consumers per layer/projection")
        group=next(j for j,(oi,_,_) in enumerate(candidates) if t<=opwin[oi][0]);oi,buf2,stage2=candidates[group]
        check((buf,stage)==(buf2,stage2) and b<=kernel_span[oi][0] and stream in kernel_span[oi][2],
              "destination or GPU chronology")
        if layer==7:
            if labels[i][0]!="A":check(group==0 and candidates[1][1:]==(buf,stage),"paired target reuses destination")
            l7[i].append((p,off,n));target_order[i].append((a,b))
        else:
            source=(layer,p,group,shard,disk,n)
            check(source not in exact[i],"duplicate key for layer, projection, group, shard and byte range")
            exact[i][source]=(buf,stage,b-a)
    sum_copies=lambda cp:{"calls":len(cp),"bytes":sum(v[2] for v in cp),"gpu_ns":sum(v[1]-v[0] for v in cp)}
    cases={};rest_sizes={};all_banks={md["bytes"] for md in weights.values()}
    for i,label in enumerate(labels):
        mode=label[0]; rr=route
        seq=( [(p,rs) for rs in rr for p in PROJS] if mode=="A" else
              [(p,rs) for p in PROJS for rs in rr] if mode=="S" else [(p,rr[0]|rr[1]) for p in PROJS] )
        derived=[(p,off,n) for p,rs in seq for off,n in route_extents(rs,weights[f"blk.7.ffn_{p}_exps.weight"])]
        check(l7[i]==derived,"exact routed L7 sequence")
        cons=[(oi,p) for idx,oi,ly,p in ops if idx==i and ly==7]
        check([p for oi,p in cons]==(list(PROJS)*2 if mode=="A" else [p for p in PROJS for _ in range(2)]), "L7 consumer order")
        timeline=sorted(target_order[i]+[(kernel_span[o][0],kernel_span[o][1]) for o,p in cons])
        check(all(x[1]<=y[0] for x,y in zip(timeline,timeline[1:])),"target GPU window overlap")
        all_c=sorted(h2d[i]);check(all(x[1]<=y[0] for x,y in zip(all_c,all_c[1:])),"HtoD interval overlap")
        selected=[c for c in all_c if c[3] is not None and uploads[c[3]][1]==7]
        remaining=[c for c in all_c if c[3] is None or uploads[c[3]][1]!=7]
        rest_sizes[i]=[v[2] for v in remaining];native=complete(folder/label);ph=phases[i]
        phase_totals={k:sum(b-a for p,pos,a,b,_ in ph if p==k) for k in ("apply","build","set_inputs","alloc")}
        lo,hi=early_windows[i]
        early=early_calls[i]
        busy=0 if not early else gaps_wall(early,{"request_ns":lo,"return_ns":hi})["active_union"]
        check(len(work[i])==(2 if mode=="A" else 1) and all(v[1]<=w[0] for v,w in zip(work[i],work[i][1:])), "sequential workspace calls")
        fb=folder/label/"fallback.tsv"
        untagged_banks=sum(c[3] is None and c[2] in all_banks for c in all_c)
        check(not untagged_banks and (not fb.exists() or not fb.read_bytes()),"unexpected full expert-bank transfer")
        wall=gaps_wall(gpu[i],qs[i])
        cases[label]={"mode":mode,"native_prefill_ms":prompt_us(qs[i])/1000,"request_wall_ns":sum(wall.values()),"wall_parts_ns":wall,
                      "L7":sum_copies(selected),"remaining":sum_copies(remaining),"all_HtoD":sum_copies(all_c),
                      "DtoH_bytes":directions[i][2],"kernel_count":kernels[i],"other_tracked_source_ranges":len(exact[i]),
                      "untagged_bank_sized_copies":untagged_banks,"phase_totals_ns":phase_totals,"entry_to_first_apply_ns":hi-lo,
                      "observed_CUDA_API_before_first_apply_ns":busy,"sequential_workspace_B":[x[2] for x in work[i]]}
        if native:
            completed=only(native);s2=only(z for z in ph if z[:2]==("set_inputs",767))
            cases[label]["second_input_done_to_combined_ready_ns"]=int(completed[4])-s2[3]
    contrasts={}
    for left,right in (("A1","U1"),("A2","U2"),("S1","U1"),("S2","U2")):
        i=labels.index(left);j=labels.index(right);x=cases[left];y=cases[right];sources=exact[i];target=exact[j]
        check(sources.keys()==target.keys() and Counter(rest_sizes[i])==Counter(rest_sizes[j]),"same sources and sizes")
        equal_dest=sum(sources[k][:2]==target[k][:2] for k in sources)
        same_buf=sum(sources[k][0]==target[k][0] for k in sources)
        same_off=sum(sources[k][1]==target[k][1] for k in sources)
        src_delta=sum(target[k][2]-v[2] for k,v in sources.items());res_delta=y["remaining"]["gpu_ns"]-x["remaining"]["gpu_ns"]
        contrasts[right+" minus "+left]={"wall_ns":y["request_wall_ns"]-x["request_wall_ns"],
               "L7_HtoD_bytes":y["L7"]["bytes"]-x["L7"]["bytes"],"all_HtoD_bytes":y["all_HtoD"]["bytes"]-x["all_HtoD"]["bytes"],
               "L7_copy_ns":y["L7"]["gpu_ns"]-x["L7"]["gpu_ns"],"remaining_copy_ns":res_delta,
               "all_HtoD_ns":y["all_HtoD"]["gpu_ns"]-x["all_HtoD"]["gpu_ns"],
               "size_matches_at_same_remaining_index":sum(a==b for a,b in zip(rest_sizes[i],rest_sizes[j])),
               "matched_sources":len(sources),"matched_source_bytes":sum(k[-1] for k in sources),
               "same_buffer_identifier":same_buf,"same_stage_offset":same_off,"same_buffer_and_offset":equal_dest,
               "matched_source_duration_delta_ns":src_delta,"other_unmatched_HtoD_duration_delta_ns":res_delta-src_delta}
    return {"pid":launch["pid"],"labels_in_order":labels,"raw_rows":meta["rows"],"raw_sha256":file["raw_sha256"],
            "matched_uploads":len(uploads),"matched_operator_nodes":len(ops),"matched_graph_submissions":len(opwin),
            "cases":cases,"contrasts":contrasts}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("bundle",type=Path)
    bundle=p.parse_args().bundle.resolve();e=bundle/"evidence";plan=read(bundle/"PLAN.json");f=read(e/"inputs.json")
    route,numbers=numeric(bundle,plan,f);ids=f["prefix"]+f["suffix"][:256];t=timing(e,plan,ids);tr=diagnostic(e,plan,route,ids)
    check(t["pid"]!=tr["pid"], "timing and trace were separate processes")
    print(json.dumps({"timing":t,"diagnostic":tr,"numeric":numbers,"allocation_only":allocations(e)},
                     indent=2,ensure_ascii=False,allow_nan=False))


if __name__=="__main__":
    main()
