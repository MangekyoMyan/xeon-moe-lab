"""Recompute hardware summaries and exact QA rows on Linux without the model or GPUs."""
from compute import *
import subprocess
import sys

def main():
    manifest=j(R/"MANIFEST.json")
    assert set(manifest)=={str(p.relative_to(R)) for p in R.rglob("*") if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts and p.name!="MANIFEST.json"}
    for name,record in manifest.items():
        p=R/name
        assert sha(p)==record["sha256"] and p.stat().st_size==record["bytes"],name
    code=j(R/"CODE.json")
    for name,h in code["modules"].items():assert sha(R/"source"/name)==h
    from verify_edits import verify
    edits=verify(R)
    summary=report()
    assert summary==j(R/"SUMMARY.json")
    a=j(E/"initial-inventory.json");b=j(E/"final-inventory.json")
    for key,prior in a.items():
        sets=lambda v:{(x["sha"],x["bytes"]) for x in v["usage"]["blobs"]}
        assert sets(prior)<=sets(b[key])
        assert all(x in b[key]["branches"] for x in prior["branches"])
    a=j(E/"initial-pins.json");b=j(E/"final-pins.json")
    def marks(r):return {(v["catalog"],x["name"],x["sid"],x["sha"],x["bytes"],x["position"]) for v in r["catalogs"] for x in v["marks"]}
    assert marks(a)<=marks(b) and b["resident_file_bytes"]-a["resident_file_bytes"]==summary["growth"]["bytes"]
    assert all(x["disk_backup_verified"] and x["ram_image_verified"] and x["resident_pages"]==x["total_pages"] for v in b["catalogs"] for x in v["marks"])
    final=summary["final"];assert max(v["end"] for v in final["windows"])<=final["deadline"]["hard_end_unix"]
    subprocess.run([sys.executable,"-B","-m","unittest","discover","-q"],cwd=R/"source",check=True)
    print(json.dumps(dict(files=len(manifest),position=summary["growth"]["position"],marks=len(marks(b)),confirmed_QA_rows=summary["growth"].get("qa",{}).get("whole_FP32_rows",0),within_time=True,verified_edit_cases=edits)))
if __name__=="__main__":main()
