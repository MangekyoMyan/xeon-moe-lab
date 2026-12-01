"""Match routed uploads across arms of the published ae43cf8 GPU trace. Standard library only."""
import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
import struct


RECORD = struct.Struct("<8I4Q")
TRACE_SHA = "e1c72a546be7096c1b0c7ea5bed41c4c4fc40196e2cd2b9280a74b11d8b65029"


def read_json(path):
    return json.loads(path.read_bytes())


class Windows:
    """Index sorted, non-overlapping host intervals."""
    def __init__(self, rows):
        self.rows = rows
        self.starts = [r[0] for r in rows]
        assert all(a[1] <= b[0] for a, b in zip(rows, rows[1:]))

    def at(self, start, end):
        index = bisect_right(self.starts, start) - 1
        if index >= 0 and start <= end <= self.rows[index][1]:
            return index
        return None


@dataclass
class Count:
    copies: int = 0
    bytes: int = 0
    gpu_ns: int = 0

    def add(self, size, duration):
        self.copies += 1
        self.bytes += size
        self.gpu_ns += duration


def analyze(root):
    evidence = root / "evidence"
    trace = evidence / "trace"
    file = read_json(trace / "file.json")
    cap = read_json(trace / "complete.json")
    labels = file["labels"]
    assert labels == ["A1", "U1", "S1", "S2", "U2", "A2"]
    pid = read_json(evidence / (file["run"] + "-ready.json"))["pid"]
    bits = gzip.decompress((trace / "activity.bin.gz").read_bytes())
    assert hashlib.sha256(bits).hexdigest() == file["raw_sha256"] == TRACE_SHA
    assert len(bits) == RECORD.size * file["rows"] == RECORD.size * cap["rows"]
    assert not any(cap[k] for k in ("dropped", "dropped_before", "overflow", "errors", "unexpected"))

    requests = [read_json(evidence / file["cases"][label]["case"] / "request.json") for label in labels]
    rq = Windows([(r["request_ns"], r["return_ns"]) for r in requests])
    headers = read_json(evidence / "expert-headers.json")
    consumers = defaultdict(list)
    submissions = []
    for line in (trace / "consumers.tsv").read_text().splitlines():
        a, b, tid, seq, layer, proj, buf, stage = line.split()
        a, b, tid, seq, layer, buf, stage = map(int, (a, b, tid, seq, layer, buf, stage))
        if not submissions or submissions[-1] != (a, b, tid, seq):
            submissions.append((a, b, tid, seq))
        consumers[rq.at(a, b), layer, proj].append((a, len(submissions)-1, tid, buf, stage))
    submit = Windows(submissions)

    uploads = []
    for line in (trace / "uploads.tsv").read_text().splitlines():
        a, b, tid, layer, proj, offset, size, shard, disk, buf, stage = line.split()
        a, b, tid, layer, offset, size, disk, buf, stage = map(int, (a, b, tid, layer, offset, size, disk, buf, stage))
        arm = rq.at(a, b)
        assert arm is not None
        hdr = headers[f"blk.{layer}.ffn_{proj}_exps.weight"]
        assert (shard, disk) == (hdr["file"], hdr["offset"] + offset)
        assert offset % hdr["stride"] == 0 and 0 <= offset < offset + size <= hdr["bytes"]
        two = consumers[arm, layer, proj]
        assert len(two) == 2
        group = bisect_left([row[0] for row in two], b)
        assert group < 2 and two[group][2:] == (tid, buf, stage)
        key = (layer, proj, group, shard, disk, size)
        uploads.append((a, b, tid, arm, key, buf, stage, two[group][1]))
    host = Windows(uploads)

    kinds = cap["types"]
    apis = read_json(evidence / "api-names.json")["names"]
    memcpy = {int(n) for n, name in apis["runtime"].items() if name.startswith("cudaMemcpyAsync_")}
    launch = {(kinds[api], int(n)) for api in ("runtime", "driver") for n, name in apis[api].items()
              if "LaunchKernel" in name or "GraphLaunch" in name}
    transfers = {}
    launches = {}
    for kind, cb, _, _, _, corr, proc, tid, a, b, status, _ in RECORD.iter_unpack(bits):
        if status != 0:
            continue
        if kind == kinds["runtime"] and cb in memcpy:
            idx = host.at(a, b)
            if idx is not None:
                assert (proc, tid) == (pid, uploads[idx][2]) and corr not in transfers
                transfers[corr] = idx
        if (kind, cb) in launch:
            idx = submit.at(a, b)
            if idx is not None:
                assert (proc, tid) == (pid, submissions[idx][2]) and launches.get(corr, idx) == idx
                launches[corr] = idx
    assert len(transfers) == len(uploads) == len(set(transfers.values()))

    copy_events = {}
    first_kernel = {}
    kernel_streams = defaultdict(set)
    counts = {label: {name: Count() for name in ("L7_three_routed", "tracked_other_routed", "unattributed_remaining", "all_remaining")}
              for label in labels}
    for kind, cb, dev, _, stream, corr, other, flags, a, b, size, _ in RECORD.iter_unpack(bits):
        if kind == kinds["kernel"] and corr in launches:
            sub = launches[corr]
            first_kernel[sub] = min(first_kernel.get(sub, a), a)
            kernel_streams[sub].add(stream)
        if kind != kinds["copy"] or cb != 1:
            continue
        arm = rq.at(a, b)
        if arm is None:
            continue
        linked = {transfers[c] for c in (corr, other) if c in transfers}
        bucket = "unattributed_remaining"
        if linked:
            assert len(linked) == 1
            idx = linked.pop()
            _, _, _, owner, key, _, _, _ = uploads[idx]
            assert dev == 0 and arm == owner and size == key[-1] and idx not in copy_events
            assert flags >> 16 in (1, 2) and flags & 65535 == 3
            copy_events[idx] = (a, b, stream)
            bucket = "L7_three_routed" if key[0] == 7 else "tracked_other_routed"
        counters = counts[labels[arm]]
        counters[bucket].add(size, b-a)
        if bucket != "L7_three_routed":
            counters["all_remaining"].add(size, b-a)
    assert len(copy_events) == len(uploads) and len(first_kernel) == len(submissions)

    matched = defaultdict(dict)
    for idx, (host_begin, _, _, arm, key, buf, stage, sub) in enumerate(uploads):
        begin, end, stream = copy_events[idx]
        assert end <= first_kernel[sub] and stream in kernel_streams[sub]
        if key[0] != 7:
            values = matched[labels[arm]]
            assert key not in values
            values[key] = (buf, stage, host_begin, begin)
    pairs = {}
    for left, right in (("S1", "U1"), ("S2", "U2"), ("A1", "U1"), ("A2", "U2")):
        x, y = matched[left], matched[right]
        assert x.keys() == y.keys()
        orders = {}
        for clock, field in (("host", 2), ("GPU", 3)):
            order_x = sorted(x, key=lambda k: x[k][field])
            order_y = sorted(y, key=lambda k: y[k][field])
            assert len(set(r[field] for r in x.values())) == len(x)
            assert len(set(r[field] for r in y.values())) == len(y)
            orders[clock] = sum(a == b for a, b in zip(order_x, order_y))
        pairs[f"{left}_to_{right}"] = {
            "same_source_and_logical_consumer": len(x), "matched_bytes": sum(k[-1] for k in x),
            "same_buffer_descriptor": sum(x[k][0] == y[k][0] for k in x),
            "same_stage_relative_offset": sum(x[k][1] == y[k][1] for k in x),
            "same_buffer_and_offset": sum(x[k][:2] == y[k][:2] for k in x),
            "same_sequence_index_among_tracked_other_routed": orders,
            "GPU_time_delta_ns_right_minus_left": {
                name: counts[right][name].gpu_ns - counts[left][name].gpu_ns for name in counts[left]
            },
        }
    return {
        "commit": "ae43cf8a01f5c2e73383123db227847478604ea4", "trace_sha256": TRACE_SHA,
        "scope": "Reanalysis of recorded diagnostic data. Buffer IDs denote process-local ggml descriptors. They do not identify a physical GPU allocation generation.",
        "remaining": "All HtoD excluding the three routed L7 expert projections. The source, consumer, destination and order comparison covers tracked other routed weights only. The all_remaining time delta also includes 279 unattributed transfers per request.",
        "arms": {arm: {k: vars(c) for k, c in counters.items()} for arm, counters in counts.items()},
        "comparisons": pairs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use ordinary Python so the verification assertions run.")
    result = json.dumps(analyze(args.bundle), indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    else:
        print(result, end="")
