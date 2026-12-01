#!/usr/bin/env python3
"""Recompute the published CPU-only measurements from their per-slot observations.

Uses Python's standard library. Does not execute package code, build a library,
allocate model weights, start a benchmark, or rerun the prior GPU study.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median


SECTIONS = ("logical_state", "resize_bytes", "ggml_init_and_replace", "empty_graph")
COUNTERS = ("wall_ns", "cpu_ns", "minor", "major")
FOOT_PHASES = ("before", "after_construct", "after_reset", "after_destroy")
MIB = 1 << 20


def verify(test, message):
    if not test:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def median_range(values):
    return {"median": median(values), "range": [min(values), max(values)]}


def source_identity(bundle):
    build = read(bundle / "CPU_BUILD.json")
    detailed = read(bundle / "CPU_SECTIONS_BUILD.json")
    graph = bundle / "source/llama-graph.cpp"
    plain = bundle / "hardware/cpu_probe.cpp"
    instr = bundle / "hardware/cpu_reset_sections.cpp"
    stock = bundle / "hardware/stock-reset.cpp.txt"
    verify(sha(graph) == build["graph_cpp"] == detailed["original_sha256"] and
           sha(plain) == build["source"] and sha(instr) == detailed["instrumented_source_sha256"] and
           sha(stock) == detailed["unchanged_extracted_reset_sha256"], "distributed source identities")
    body = stock.read_text().strip()
    verify(body in graph.read_text(), "reference reset body")
    signature = "void llm_graph_result::reset() {"
    core = instr.read_text().split(signature, 1)[1].split("\n}", 1)[0]
    debiased = [line.strip() for line in (signature+core+"\n}").splitlines()
                if line.strip() and not line.strip().startswith("ticks[")]
    verify(debiased == [line.strip() for line in body.splitlines() if line.strip()], "instrumented reset body")
    providers = read(bundle/"evidence/cpu-providers.json")
    p, s = providers["cpu-probe"], providers["cpu-sections"]
    verify(p["binary_sha256"] == build["binary"] and s["binary_sha256"] == detailed["binary_sha256"]
           and p["arith"] == s["arith"], "provider comparison")
    for evidence in (p, s):
        verify(evidence["affinity"] == [0] and "interleave:0-1" in evidence["area_policies"], "provider CPU/NUMA")
        for name, v in evidence["arith"].items():
            verify(Path(v["path"]).name == name and v["inode"] > 0, "provider path/inode receipt")
    for artifact,key in (("libllama.so.0.8.0","libllama"),("libggml-base.so.0.28.0","ggml_base"),
                         ("libggml-cpu.so.0.28.0","cpu")):
        verify(p["arith"][artifact]["sha256"] == build[key], "provider SHA")
    return {"candidate_libllama_sha256": build["libllama"], "candidate_ggml_base_sha256": build["ggml_base"],
            "source_reset_sha256": sha(stock), "provider_observation": "separate unscored run for each executable",
            "binaries_in_public_input": [n for n in ("cpu-probe","cpu-sections","cpu-resident") if (bundle/n).is_file()]}


def expected_order(mode, with_sections, count):
    calls = []
    for rep in range(count):
        principal = "reset" if mode == "reset" and rep > 0 else "construct"
        for slot in range(3):
            calls.append((rep,slot,principal))
            if with_sections:
                calls += [(rep,slot,name) for name in SECTIONS]
        if mode == "fresh" or rep == count-1:
            calls += [(rep,slot,"destroy") for slot in (2,1,0)]
    return calls


def parse_process(block, case, detailed, limit, count, capacities):
    rows = case["rows"]; mode = case["mode"]
    verify([(r["rep"],r["slot"],r["op"]) for r in rows] == expected_order(mode,detailed,count),
           f"process {block} operation order and coverage")
    by_rep = defaultdict(lambda: defaultdict(list))
    for r in rows:
        slot = r["slot"]; nodes = r["limit"] if "limit" in r else r["nodes"]
        verify(nodes == limit*(2 if slot == 2 else 1) and r["bytes"] == r["capacity"] > 0 and
               all(isinstance(r[f],int) and r[f] >= 0 for f in COUNTERS), "row shape/counters")
        capacities[slot].add(r["bytes"])
        by_rep[r["rep"]][r["op"]].append(r)
    result = []
    for rep in range(count):
        triple = {}
        for op, slots in by_rep[rep].items():
            verify({r["slot"] for r in slots} == {0,1,2} and len(slots)==3, "triple")
            triple[op] = {f:sum(r[f] for r in slots) for f in COUNTERS}
        if detailed:
            main = "construct" if rep==0 or mode=="fresh" else "reset"
            for metric in COUNTERS:
                verify(sum(triple[op][metric] for op in SECTIONS) <= triple[main][metric], "nested counter totals")
        result.append(triple)
    return {"block":block, "mode":mode, "reps":result}


def report_event(groups, rep_ids, name):
    pooled = []
    processes = []
    for process in groups:
        triples = [process["reps"][r][name] for r in rep_ids]
        pooled += triples
        times = [v["wall_ns"] for v in triples]
        processes.append({"block":process["block"],"n":len(triples),"wall_ns":median_range(times),
                          "cpu_median_ns":median(v["cpu_ns"] for v in triples),
                          "minor_median":median(v["minor"] for v in triples)})
    proc_medians = [p["wall_ns"]["median"] for p in processes]
    return {"n_processes":len(processes),"n_triples":len(pooled),"pooled_wall_ns":median_range([r["wall_ns"] for r in pooled]),
            "pooled_cpu_ns":median_range([r["cpu_ns"] for r in pooled]),
            "minor_fault_distribution":dict(sorted(Counter(r["minor"] for r in pooled).items())),
            "major_fault_distribution":dict(sorted(Counter(r["major"] for r in pooled).items())),
            "per_process":processes, "process_wall_medians_ns":median_range(proc_medians)}


def report_arm(processes, mode, n, with_sections):
    groups = [p for p in processes if p["mode"] == mode]
    verify(len(groups)==4, "number of processes in arm")
    reps = range(1,n)
    principal = "construct" if mode=="fresh" else "reset"
    result = {"first_construct":report_event(groups,[0],"construct"),
              "later_"+principal:report_event(groups,reps,principal),
              "destroy":report_event(groups,reps if mode=="fresh" else [n-1],"destroy")}
    if mode=="fresh":
        intervals = [p["reps"][r]["construct"]["wall_ns"]+p["reps"][r]["destroy"]["wall_ns"] for p in groups for r in reps]
        result["same_repetition_construct_plus_destroy_wall_ns"]=median_range(intervals)
    if with_sections:
        for op in SECTIONS:
            result["later_"+op]=report_event(groups,reps,op)
        warm = [p["reps"][r] for p in groups for r in reps]
        result["resize_pct_of_same_repetition_outer_wall"]=median_range(
            [100*v["resize_bytes"]["wall_ns"]/v[principal]["wall_ns"] for v in warm])
        result["reps_with_all_outer_minor_faults_in_resize"]=sum(v["resize_bytes"]["minor"]==v[principal]["minor"] for v in warm)
    return result


def report_residency(e, nbytes):
    data = read(e/"cpu-residency.json")
    accepted=[]
    for run in data["runs"]:
        verify(tuple(run)==FOOT_PHASES, "residency phase order")
        base=run["before"]; row={}
        for name in FOOT_PHASES:
            v=run[name]; allocated=name in ("after_construct","after_reset")
            verify((v["cpu"],v["mempolicy"],v["nodemask"],v["thp_disabled"]) == (0,3,3,1) and
                   v["size_B"]==v["capacity_B"]==(nbytes if allocated else 0) and
                   v["resident_buffer_pages"]==v["buffer_pages"] and (v["buffer_pages"]>0)==allocated,
                   "residency CPU/NUMA/THP or resident pages")
            row[name]={"anon_above_baseline_B":v["anon_B"]-base["anon_B"], "rss_above_baseline_B":v["rss_B"]-base["rss_B"],
                       "buffer_pages":v["buffer_pages"],"resident_buffer_pages":v["resident_buffer_pages"]}
        accepted.append(row)
    verify(len(accepted)==4,"residency process count")
    per_phase={name:{f:median_range([r[name][f] for r in accepted]) for f in accepted[0][name]} for name in FOOT_PHASES}
    return {"n_processes":len(accepted),"processes":accepted,"summary":per_phase}


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("bundle",type=Path)
    root=ap.parse_args().bundle.resolve();e=root/"evidence"
    identity=source_identity(root)
    inter=read(e/"cpu-interleaved.json");default=read(e/"cpu-screen.json")
    inv=default["inventory"];n=inter["per_process_repetitions"];limit=max(128*40,32*inv["loaded_descriptors"])
    verify(n==12 and inv["devices"]==0 and not inv["weight_payload_allocated"] and inv["ubatch"]==128
           and inv["backend_samplers"]==0 and not inv["training"] and inv["limit"]==limit==inter["limit"], "model inventory")
    verify(inter["cpu"]==default["fixed_cpu"]==0 and not inter["weight_payload_allocated"] and
           inter["actual_library_sha256"]==identity["candidate_libllama_sha256"], "scope and candidate")
    capacities=defaultdict(set);studies={}
    for tag, detailed, cases in (("interleaved_provider",False,[v for v in inter["cases"] if not v["detailed"]]),
                                 ("interleaved_instrumented",True,[v for v in inter["cases"] if v["detailed"]]),
                                 ("OS_default_provider",False,[default["raw"][str(i)] for i in range(len(default["raw"]))])):
        order=[v["mode"] for v in cases];declared=default["separate_process_order"] if tag.startswith("OS") else inter["process_order"]
        verify(order==declared and len(cases)==8 and [v.get("block",i) for i,v in enumerate(cases)]==list(range(8)),
               "process launch order")
        if tag.startswith("OS"):
            verify(all(x["start_ns"] < x["end_ns"] for x in cases) and all(x["end_ns"]<=y["start_ns"] for x,y in zip(cases,cases[1:])),
                   "default-policy process windows")
        processes=[parse_process(i,c,detailed,limit,n,capacities) for i,c in enumerate(cases)]
        studies[tag]={"launch_modes":order, "processes_per_arm":4, "repetitions_per_process":n,
                      "arms":{m:report_arm(processes,m,n,detailed) for m in ("fresh","reset")}}
    verify(set(capacities)=={0,1,2} and all(len(v)==1 for v in capacities.values()),"constant slot byte sizes")
    slot_bytes=[next(iter(capacities[s])) for s in range(3)]
    ordinary=read(e/"ordinary-api.json")
    output={"commit":"77045d4304947a49ac0fcc62ed68e8dbbc169a54","source_and_providers":identity,"inventory":inv,
            "limits":[limit,limit,2*limit],"slot_byte_capacities":slot_bytes,"aggregate_bytes":sum(slot_bytes),
            "aggregate_MiB":sum(slot_bytes)/MIB,
            "studies":studies,"residency":report_residency(e,sum(slot_bytes)),
            "new_GPU_trials_as_recorded":ordinary["new_gpu_trials"],"old_GPU_trace_replayed_by_this_script":False}
    print(json.dumps(output,indent=2,ensure_ascii=False,allow_nan=False))


if __name__=="__main__":
    main()
