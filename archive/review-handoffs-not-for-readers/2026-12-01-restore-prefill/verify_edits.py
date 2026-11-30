"""Derive the two recorded edit boundaries from the released normalized token bytes."""
import gzip
import hashlib
import json
import struct
from pathlib import Path

def verify(root):
    e=Path(root)/"evidence"
    source=e/"edit-ids.json"
    v=json.loads(source.read_bytes());base=gzip.decompress((e/"base-65536.i32le.gz").read_bytes())
    assert len(base)==4*v["base_position"]==4*65536
    assert hashlib.sha256(base).hexdigest()==v["base_ids_sha256"]
    receipts=e/"old-edit-receipts" if (e/"old-edit-receipts").is_dir() else e
    tails={}
    for tag,item in v["sequences"].items():
        raw=(receipts/(tag+".json")).read_bytes();d=json.loads(raw)
        assert hashlib.sha256(raw).hexdigest()==item["original_receipt_sha256"]
        ids=item["ids_after_base"];tails[tag]=ids
        full=base+struct.pack("<"+"i"*len(ids),*ids)
        assert hashlib.sha256(full).hexdigest()==item["full_ids_sha256"]==d["input_sha"]
        assert len(full)//4==d["result"]["processed"]==item["processed"]
    output={}
    for tag,plan in v["cases"].items():
        a=tails[plan["previous"]];b=tails[tag]
        matched=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))
        prior=json.loads((receipts/(tag+".json")).read_bytes())
        rec=prior["result"]["resume"]
        assert 65536+matched==plan["common"]==rec["common_prefix"]
        assert matched==plan["old_replayed"]==rec["old_replayed"]
        assert len(b)-matched==plan["new_input"]==rec["new_input"]
        assert prior["previous_length"]==65536+len(a)
        assert rec["from_position"]==65536 and rec["native_restore_receipt"]["filename"]==".ram-"+v["image_sha256"]+".slot"
        output[tag]=dict(common=65536+matched,old_replayed=matched,new_input=len(b)-matched)
    return output

if __name__=="__main__":print(json.dumps(verify(Path(__file__).resolve().parent)))
