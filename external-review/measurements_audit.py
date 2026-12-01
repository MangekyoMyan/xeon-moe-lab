"""Recount the paired-expert release directly from evidence, using only Python's standard library.

Run: python3 -B measurements_audit.py /path/to/unpacked/bundle > measurements.json
No files in the bundle are written, and no publisher code or GPU tools are executed.
"""
import argparse
from collections import Counter, defaultdict, namedtuple
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
import struct


MODE = {"primary": ("serial", "union"), "same_order": ("projection_repeat", "union"),
        "repeat": ("serial", "serial")}
PROJ = ("gate", "up", "down")
ROW = struct.Struct("<8I4Q")
Event = namedtuple("Event", "kind id device context stream correlation extra1 extra2 start end value extra64")


def read(path):
    return json.loads(path.read_bytes())


def raw_activities(directory):
    compressed = (directory / "activity.bin.gz").read_bytes()
    raw = gzip.decompress(compressed)
    capture = read(directory / "complete.json")
    hashes = read(directory / "trace-file.json")
    assert sha256(compressed).hexdigest() == hashes["compressed_sha256"]
    assert sha256(raw).hexdigest() == hashes["raw_sha256"]
    assert len(raw) == hashes["bytes"] == capture["rows"] * ROW.size
    assert not any(capture[s] for s in ("errors", "overflow", "dropped", "dropped_before", "unexpected"))
    return [Event(*r) for r in ROW.iter_unpack(raw)], capture


def pair_stat(pairs):
    refs, candidates, deltas = [], [], []
    by_order = defaultdict(list)
    for ref, candidate, order in pairs:
        refs.append(ref)
        candidates.append(candidate)
        deltas.append(ref - candidate)
        by_order[order].append(ref - candidate)
    ordered = sorted(deltas)
    half = len(ordered) // 2
    return {
        "reference_median": median(refs), "candidate_median": median(candidates),
        "paired_saving_median": median(deltas), "paired_saving_mean": mean(deltas),
        "paired_saving_middle_half": [median(ordered[:half]), median(ordered[-half:])],
        "paired_saving_range": [ordered[0], ordered[-1]],
        "blocks_with_positive_saving": sum(v > 0 for v in deltas),
        "median_pct_saved_within_block": median(100 * (r-c)/r for r, c in zip(refs, candidates)),
        "median_reference_over_candidate": median(r/c for r, c in zip(refs, candidates)),
        "median_saving_by_order": {order: median(vals) for order, vals in sorted(by_order.items())},
    }


def timings(e):
    rows = read(e / "timed/measurements.json")
    blocks = defaultdict(list)
    for r in rows:
        assert r["joined_matches_live"] == [True, True]
        assert r["start_ns"] <= r["anchor_ack_ns"] <= r["range_build_begin"] <= r["range_build_end"] <= r["end_ns"]
        assert r["wall_ms"] == (r["end_ns"] - r["start_ns"])/1e6
        assert r["range_build_ns"] == r["range_build_end"] - r["range_build_begin"]
        assert 0 < r["group0_device_ms"] < r["group1_device_ms"]
        blocks[r["family"], r["rep"]].append(r)
    assert (len(rows), len(blocks), len({r["linux_main_tid"] for r in rows})) == (96, 24, 1)
    result = {"individual_trials": len(rows), "joined_outputs_checked_by_runner": 2 * len(rows),
              "first_start_to_last_end_s": (rows[-1]["end_ns"]-rows[0]["start_ns"])/1e9}
    for family, (ref, candidate) in MODE.items():
        data = defaultdict(list)
        order_counts = Counter()
        for (name, _), runs in blocks.items():
            if name != family:
                continue
            assert [r["index"] for r in runs] == [0, 1, 2, 3]
            assert len({r["block"] for r in runs}) == len({r["reverse"] for r in runs}) == 1
            outer, inner = (runs[0], runs[3]), (runs[1], runs[2])
            order = "BAAB" if runs[0]["reverse"] else "ABBA"
            left, right = (inner, outer) if order == "BAAB" else (outer, inner)
            assert all(r["mode"] == ref for r in left) and all(r["mode"] == candidate for r in right)
            order_counts[order] += 1
            for key in ("wall_ms", "group0_device_ms", "group1_device_ms", "range_build_ns"):
                data[key].append((mean(r[key] for r in left), mean(r[key] for r in right), order))
        assert order_counts["ABBA"] == order_counts["BAAB"] > 0
        result[family] = {"reference": ref, "candidate": candidate, "blocks": sum(order_counts.values()),
                          "order_counts": order_counts, **{k: pair_stat(v) for k, v in data.items()}}
    return result


def transfer_spans(ids, width, count=384):
    # A maximal run ends at each selected expert whose successor is absent.
    starts = sorted(i for i in ids if i-1 not in ids)
    ends = sorted(i for i in ids if i+1 not in ids)
    return [[lo*width, (hi-lo+1)*width + (min(512, width) if hi+1 < count else 0)]
            for lo, hi in zip(starts, ends, strict=True)]


def routes(e):
    ordered = read(e / "group1/routes.json")["ordered"]
    assert ordered == read(e / "group0/routes.json")["ordered"] and len(ordered) == 8
    for group in ordered:
        assert len(group) == 768 and len(set(group) - set(range(384))) == 0
        assert all(len(set(group[t:t+6])) == 6 for t in range(0, 768, 6))
    active = {}
    for row in read(e / "group1/host-route-counts.json"):
        counts, key = row["counts"], (row["layer"], row["group"])
        assert key not in active and len(counts) == 384 and sum(counts) == 768 and min(counts) >= 0
        if key[0] == 7:
            ordered_counts = Counter(ordered[key[1]])
            assert [ordered_counts[i] for i in range(384)] == counts
        active[key] = {i for i, n in enumerate(counts) if n}
    widths = defaultdict(dict)
    for item in read(e / "expert-metadata.json")["rows"]:
        width = item["bytes_per_expert"]
        assert width * 384 == item["tensor_bytes"] and item["projection"] not in widths[item["layer"]]
        widths[item["layer"]][item["projection"]] = width

    a, b = active[7, 0], active[7, 1]
    spans = {(g, p): transfer_spans(ids, widths[7][p])
             for g, ids in ((0, a), (1, b), (-1, a | b)) for p in PROJ}
    model = read(e / "model-layer.json")
    for g in (0, 1):
        observed = read(e / f"group{g}/ranges.json")
        for projection in PROJ:
            tensor = f"blk.7.ffn_{projection}_exps.weight"
            selected = [r for r in observed if r["group"] == g and tensor in r["name"]]
            assert [[r["offset"], r["bytes"]] for r in selected] == spans[g, projection]
            assert all(r["source_file"] == model[tensor]["file"] and
                       r["source_offset"] == model[tensor]["offset"] + r["offset"] for r in selected)

    cells = []
    for layer in sorted({l for l, _ in active}):
        assert set(widths[layer]) == set(PROJ)
        for first in (0, 2, 4, 6):
            one, two = active[layer, first], active[layer, first+1]
            totals = []
            for ids in (one, two, one | two):
                base = len(ids) * sum(widths[layer].values())
                ends = [i for i in ids if i+1 not in ids]
                pad = sum(i < 383 for i in ends) * sum(min(512, w) for w in widths[layer].values())
                totals.append((base + pad, len(ends) * len(PROJ)))
            (x, nx), (y, ny), (z, nz) = totals
            cells.append(dict(layer=layer, first=first, separate=x+y, union=z, saved=x+y-z,
                              separate_copies=nx+ny, union_copies=nz, fraction_saved=(x+y-z)/(x+y)))
    assert len(cells) == 148 and len(active) == 296
    aggregate = {k: sum(c[k] for c in cells) for k in ("separate", "union", "saved", "separate_copies", "union_copies")}
    local = next(c for c in cells if c["layer"] == 7 and c["first"] == 0)
    payload = len(a & b) * sum(widths[7].values())
    return spans, {
        "local": {"unique": [len(a), len(b)], "shared": len(a & b), "union": len(a | b),
                  "raw_weight_payload_saved_B": payload, "padding_saved_B": local["saved"]-payload,
                  "local_cell": local},
        "conditional_route_estimate": {
            "observed_layer_ids": sorted({l for l, _ in active}), "layer_pair_cells": len(cells),
            **aggregate, "fraction_saved": aggregate["saved"]/aggregate["separate"],
            "lowest_fraction_cell": min(cells, key=lambda c: c["fraction_saved"]),
            "highest_fraction_cell": max(cells, key=lambda c: c["fraction_saved"]),
            "remaining_147_cells_candidate_B": aggregate["saved"]-local["saved"],
            "by_adjacent_pair_B": {f"{g}/{g+1}": sum(c["saved"] for c in cells if c["first"] == g)
                                   for g in (0, 2, 4, 6)},
        },
    }


def trace(e, spans):
    rows, meta = raw_activities(e / "trace")
    types = meta["types"]
    api_names = read(e / "api-names.json")["names"]
    kernel_names = read(e / "trace/names.json")
    gpu_kinds = {types[k] for k in ("copy", "peer", "memset", "kernel")}
    results, histograms = {}, []
    for trial in read(e / "trace/measurements.json"):
        mode, start, end = trial["mode"], trial["start_ns"], trial["end_ns"]
        assert mode not in results and trial["joined_matches_live"] == [True, True]
        gpu = sorted((r for r in rows if r.kind in gpu_kinds and r.start < end and r.end > start), key=lambda r: r.start)
        assert all(start <= r.start < r.end <= end for r in gpu)
        assert all(r.end <= s.start for r, s in zip(gpu, gpu[1:]))
        cpu = [r for r in rows if r.kind in {types["runtime"], types["driver"]} and start <= r.start <= r.end <= end]
        def api_name(r):
            return api_names["runtime" if r.kind == types["runtime"] else "driver"].get(str(r.id), "")
        copies = [r for r in gpu if r.kind == types["copy"]]
        kernels = [r for r in gpu if r.kind == types["kernel"]]
        assert not any(r.kind == types["peer"] for r in gpu)
        h2d = [r for r in copies if r.id == 1]
        weights, linked_kernels, operations = [], [], []
        previous_end = start
        for op in trial["ops"]:
            kind, group, proj = op["kind"], op["group"], op["projection"]
            calls = [r for r in cpu if op["begin"] <= r.start <= r.end <= op["end"] and r.value == 0]
            if kind == "copy":
                ranges = spans[group, proj]
                assert ranges == op["ranges"]
                corr = {r.correlation for r in calls if r.kind == types["runtime"] and api_name(r).startswith("cudaMemcpyAsync_")}
                matched = [r for r in h2d if r.correlation in corr or r.extra1 in corr]
                assert len(corr) == len(ranges) == op["count"]
                assert [r.value for r in matched] == [n for _, n in ranges]
                assert sum(r.value for r in matched) == op["bytes"] and all(r.extra2 == (2<<16 | 3) for r in matched)
                weights.extend(matched)
            else:
                assert kind == "compute"
                corr = {r.correlation for r in calls if "LaunchKernel" in api_name(r) or "GraphLaunch" in api_name(r)}
                matched = [r for r in kernels if r.correlation in corr]
                linked_kernels.extend(matched)
            assert matched and previous_end <= matched[0].start
            previous_end = matched[-1].end
            operations.append((kind, group, proj, previous_end))
        assert len(linked_kernels) == len(set(linked_kernels)) == len(kernels)
        assert len(weights) == len(set(weights)) == trial["routed_copies"]
        assert sum(r.value for r in weights) == trial["routed_bytes"]
        histograms.append(Counter(kernel_names[r.id] for r in kernels))
        group0_end = next(t for kind, g, p, t in operations if (kind, g, p) == ("compute", 0, "down"))
        early_weights = [r for r in weights if r.end <= group0_end]
        early_kernels = [r for r in kernels if r.end <= group0_end]
        weight_B = sum(r.value for r in weights)
        weight_ns = sum(r.end-r.start for r in weights)
        weight_set = set(weights)
        extra = [r for r in h2d if r not in weight_set]
        results[mode] = {
            "host_wall_ms_in_this_single_trace": (end-start)/1e6,
            "routed_HtoD_B": weight_B, "routed_HtoD_copies": len(weights),
            "all_HtoD_B": sum(r.value for r in h2d), "other_HtoD_size_counts": Counter(r.value for r in extra),
            "DtoH_size_counts": Counter(r.value for r in copies if r.id == 2),
            "stream_synchronize_runtime_calls": sum(api_name(r).startswith("cudaStreamSynchronize_") for r in cpu),
            "routed_copy_GPU_ms": weight_ns/1e6, "effective_copy_GB_s": weight_B/weight_ns,
            "kernel_GPU_ms": sum(r.end-r.start for r in kernels)/1e6, "kernels": len(kernels),
            "device_activity_streams": sorted({r.stream for r in gpu}), "overlap_between_recorded_gpu_ops_ns": 0,
            "GPU_execution_order": [[kind, proj, g] for kind, g, proj, _ in operations],
            "through_group0_final_kernel": {
                "routed_HtoD_B": sum(r.value for r in early_weights),
                "routed_copy_GPU_ms": sum(r.end-r.start for r in early_weights)/1e6,
                "kernels": len(early_kernels), "kernel_GPU_ms": sum(r.end-r.start for r in early_kernels)/1e6,
                "last_kernel_end_after_host_trial_start_ms": (group0_end-start)/1e6},
        }
    assert set(results) == {"serial", "union", "projection_repeat"} and all(h == histograms[0] for h in histograms)
    return {"raw_records": len(rows), "dropped": meta["dropped"], "same_kernel_name_histogram": True,
            "modes": results}


def memory(e):
    rows, meta = raw_activities(e / "memory")
    mem = read(e / "memory/memory.json")
    c = mem["checkpoints"]
    assert all(r.kind == meta["types"]["memory"] and r.start == r.end for r in rows)
    device = sorted((r for r in rows if r.extra1 == 3), key=lambda r: r.start)
    live, levels = {}, [(meta["armed"], 0)]
    for r in device:
        k = r.device, r.context, r.extra64
        assert r.value > 0 and r.extra64 and meta["armed"] <= r.start <= meta["stop"]
        if r.id == 1:
            assert k not in live
            live[k] = r.value
        else:
            assert r.id == 2 and live.pop(k) == r.value
        levels.append((r.start, sum(live.values())))
    assert not live
    warm1, warm2 = c["one_group_warm"], c["two_groups_warm"]
    one = max(v for t, v in levels if t <= warm1["mono_ns"])
    two = max(v for _, v in levels)
    def interval_peak(lo, hi):
        at_start = next(v for t, v in reversed(levels) if t <= lo)
        return max([at_start] + [v for t, v in levels if lo < t <= hi])
    peaks = {m: interval_peak(c["before_"+m]["mono_ns"], c["after_"+m]["mono_ns"])
             for m in ("serial", "union", "projection_repeat")}
    assert all(v == two for v in peaks.values()) and mem["group_activation_bytes"] == [two-one, two-one]
    assert sum(r.id == 1 and r.value == mem["layout"]["physical_stage"] for r in device) == 1
    return {
        "all_memory_records": len(rows), "DEVICE_allocate_release_counts": Counter(r.id for r in device),
        "one_group_peak_DEVICE_B": one, "two_group_peak_DEVICE_B": two, "added_peak_DEVICE_B": two-one,
        "added_peak_DEVICE_MiB": (two-one)/2**20, "pair_mode_peaks_DEVICE_B": peaks,
        "physical_weight_stage_B": mem["layout"]["physical_stage"], "shared_resident_weights_B": mem["layout"]["shared_weights"],
        "other_DEVICE_B_at_peak": two-mem["layout"]["physical_stage"]-mem["layout"]["shared_weights"]-2*(two-one),
        "registered_weight_source_host_B": mem["layout"]["host_registered"],
        "warm_cuda_device_used_samples_B": [warm1["cuda_used"], warm2["cuda_used"]],
        "warm_cuda_device_used_delta_MiB": (warm2["cuda_used"]-warm1["cuda_used"])/2**20,
        "warm_host_RSS_samples_B": [warm1["host"]["VmRSS"], warm2["host"]["VmRSS"]],
        "warm_host_RSS_delta_MiB": (warm2["host"]["VmRSS"]-warm1["host"]["VmRSS"])/2**20,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Run without -O so verification is enabled")
    e = args.bundle / "evidence"
    spans, route_summary = routes(e)
    timing, traced, allocations = timings(e), trace(e, spans), memory(e)
    primary = traced["modes"]["serial"]
    candidate = traced["modes"]["union"]
    assert primary["routed_HtoD_B"] - candidate["routed_HtoD_B"] == route_summary["local"]["local_cell"]["saved"]
    output = {"timing": timing, "single_trace_each": traced, "memory_only_run": allocations,
              "routes": route_summary}
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
