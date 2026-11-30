"""Read-only inspection on the x9ram host after both model processes have exited."""
from pathlib import Path
import json
import os
import sqlite3
import subprocess
import sys
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R/"checkout/current/experiments/state-branches"))
from native import digest,image_tokens
from resident import ResidentImages,offline_status,workspace_status

def main():
    all_state=workspace_status(R/"user-store",True)
    seen=set();total=0;out=[]
    for catalog in all_state["catalogs"]:
        root=Path(catalog["catalog"]); db=sqlite3.connect((root/"branches.sqlite3").resolve().as_uri()+"?mode=ro",uri=True)
        try:
            db.row_factory=sqlite3.Row;ram=ResidentImages(root,root/"images",db)
            for m in catalog["marks"]:
                sha=m["sha"];key=(str(root),sha);size=m["bytes"]
                disk=root/"images"/(sha+".slot");hot=ram.path(sha)
                ids=db.execute("SELECT tokens FROM snapshots WHERE id=?",(m["sid"],)).fetchone()[0]
                assert m["resident_pages"]==m["total_pages"] and m["sha256_verified"] and catalog["swap_free"]
                assert hot.stat().st_dev!=disk.stat().st_dev and hot.stat().st_size==disk.stat().st_size==size
                assert image_tokens(disk,1048576)==image_tokens(hot,1048576)==ids and digest(disk)==sha
                if key not in seen:total+=size;seen.add(key)
                out.append(dict(store=root.name,name=m["name"],position=m["position"],bytes=size,
                    sha256=sha,resident_pages=m["resident_pages"],total_pages=m["total_pages"],
                    ram_device=hot.stat().st_dev,disk_device=disk.stat().st_dev,
                    full_disk_sha_and_ids=True,full_ram_sha_and_ids=True))
        finally:db.close()
    assert total==all_state["resident_file_bytes"]
    active=subprocess.check_output(["systemctl","is-active","llm-deepseek41-api.service"],text=True).strip()
    assert active=="active"
    result=dict(marks=out,unique_images=len(seen),total_actual_RAM_bytes=total,swap_free=True,
                total_MiB=total/1024**2,normal_api_active=(active=="active"))
    (R/"evidence/final-pins.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"bytes":total,"images":len(seen),"largest":max(i["position"] for i in out)}))
if __name__=="__main__":main()
