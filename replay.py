"""Verify the published measurement record without the model or changing any host caches."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from analyze import summaries,read
R=Path(__file__).resolve().parent
def main():
    files=read(R/"MANIFEST.json")
    for name,d in files.items():
        p=R/name
        with p.open("rb") as f:
            assert p.stat().st_size==d["bytes"] and hashlib.file_digest(f,"sha256").hexdigest()==d["sha256"],name
    for module,expected in read(R/"CODE.json")["modules"].items():
        assert hashlib.sha256((R/"source"/module).read_bytes()).hexdigest()==expected,module
    assert summaries()==read(R/"SUMMARY.json")
    from after_release import cases
    assert cases()==read(R/"evidence/release-after.json")
    from after_cases import cases as plans
    assert plans()==read(R/"evidence/after-cases.json")
    before=read(R/"evidence/pins-before.json");pins=read(R/"evidence/final-pins.json")
    assert pins["total_ram_bytes"]==before["resident_file_bytes"]+read(R/"SUMMARY.json")["growth"]["bytes"]
    assert all(v["ram_pages"]==v["all_pages"] and v["ram_device"]!=v["disk_device"] for v in pins["marks"])
    entry=read(R/"evidence/entry.json")
    assert entry["branch"]["processed"]==entry["initial"]["first_recovery"]["from_position"]==65536 and entry["initial"]["first_recovery"]["replayed"]==0
    subprocess.run([sys.executable,"-B","-m","unittest","discover","-q"],cwd=R/"source",check=True)
    print(json.dumps(dict(files=len(files),timing_requests=15,retained_marks=len(pins["marks"]),retained_position=65536,model_required=False)))
if __name__=="__main__":main()
