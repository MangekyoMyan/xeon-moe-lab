"""Recompute the review's main extrapolations from the previously published raw receipts."""
import csv
import json
from pathlib import Path
from statistics import median

BASE = Path(__file__).resolve().parent
PACK = BASE.parent / "checkpoint-v2-20261128/sharing"
def load(path):
    return json.loads(path.read_bytes())

def objects(value):
    if isinstance(value, dict):
        yield value
        for item in value.values():yield from objects(item)
    elif isinstance(value, list):
        for item in value:yield from objects(item)

def size(p):
    return 29776+40984*min(p,1280)+1308*p+3840*(p//2)

def main():
    notes=load(BASE/"review/measurement-notes.json")
    receipts={}
    for obs in notes["measured_image_bytes"]:
        p,n=obs["tokens"],obs["bytes"]
        assert size(p)==n
        for name in obs["source_paths"]:
            if name not in receipts:
                source=PACK/name
                docs=([json.loads(l) for l in source.read_text().splitlines()] if name.endswith(".jsonl") else load(source))
                receipts[name]=set()
                for row in objects(docs):
                    pos=row.get("position",row.get("processed"))
                    bytes_=row.get("bytes",row.get("image_bytes"))
                    if type(pos) is int and type(bytes_) is int:receipts[name].add((pos,bytes_))
        assert any((p,n) in receipts[name] for name in obs["source_paths"]),obs
    points=load(PACK/"long-evidence/anchor.json")["positions"]
    fixed=[v["receipt"]["resume"] for v in load(PACK/"long-evidence/paired.json") if v["mode"]=="fixed"]
    r=median(v["route_ms"] for v in fixed)/1000
    s=median(v["bytes"]*1000/v["pause_ms"] for v in points)
    h=1000000
    result={"measured_image_sizes_matched":len(notes["measured_image_bytes"]), "history":h, "context":1048576,
            "bytes":size(h),"warm_restore_extrapolated_seconds":size(h)*r/size(3072),
            "warm_save_extrapolated_seconds":size(h)/s,"grid_bytes":{}}
    for stride in (1024,4096,8192):
        start=max(stride,((h-16384)//stride)*stride)
        result["grid_bytes"][stride]={"all":sum(size(p) for p in range(stride,h+1,stride)),
                                      "last_16384":sum(size(p) for p in range(start,h+1,stride))}
    report=load(BASE/"review/simulation-results/SIMULATION_SUMMARY.json")
    assert abs(result["warm_restore_extrapolated_seconds"]-report["warm_1M_restore_seconds"])<1e-10
    assert abs(result["warm_save_extrapolated_seconds"]-report["warm_1M_save_pause_model_seconds"])<1e-10
    (BASE/"evidence/raw-calibration.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)
if __name__=="__main__":main()
