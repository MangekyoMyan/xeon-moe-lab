"""Replay the new study from the published evidence without a GPU, model or CUDA installation."""
from trace_analysis import *
from summarize import summary
from expert_sizes import match_sizes
from verify_edits import verify
import sys,unittest
from test_intervals import IntervalTests

def normalized(v):return json.loads(json.dumps(v))
def pin_set(v):
    return {(c["catalog"],m["name"],m["sid"],m["sha"],m["bytes"],m["position"]) for c in v["catalogs"] for m in c["marks"]}
def main():
    root=BASE;manifest=read(root/"MANIFEST.json")
    found={str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts and p.name!="MANIFEST.json"}
    assert found==set(manifest)
    for name,measure in manifest.items():
        p=root/name;assert p.stat().st_size==measure["bytes"] and digest(p)==measure["sha256"],name
    tests=unittest.TextTestRunner(verbosity=0).run(unittest.defaultTestLoader.loadTestsFromTestCase(IntervalTests))
    assert tests.wasSuccessful()
    t=gpu_summary();assert normalized(t)==read(root/"TIMELINE.json")
    z=match_sizes();assert z==read(root/"COPY_SIZES.json")
    s=summary(t,z);assert normalized(s)==read(root/"SUMMARY.json")
    old=read(E/"pins-start.json");new=read(E/"pins-final.json");assert pin_set(old)==pin_set(new) and len(pin_set(old))==8
    for r in (old,new):
        assert r["resident_file_bytes"]==801099760 and all(m["ram_image_verified"] and m["disk_backup_verified"] and m["total_pages"]==m["resident_pages"] for c in r["catalogs"] for m in c["marks"])
    a=read(E/"inventory-start.json");b=read(E/"inventory-final.json");assert a.keys()==b.keys()
    for key in a:
        assert all(a[key][f]==b[key][f] for f in ("marks","branches","usage","compat"))
        assert [(v["sha"],v["bytes"],v["positions"],v["resident"]) for v in a[key]["blobs"]]==[(v["sha"],v["bytes"],v["positions"],v["resident"]) for v in b[key]["blobs"]]
    assert s["total_new_ids_evaluated"]==2048 and s["retention"]["all_previous_disk_images"]==14 and s["same_sample"]
    print(json.dumps(dict(files=len(manifest),cupti_records=t["capture_rows"],dropped=t["dropped"],window_ns=t["span_ns"],
                    bins=len(t["one_second_bins"]),overlap_ns=t["activity_ns"]["both"],tested_ids=2048,pins=8,
                    edit_common=[verify(root)["edit-at"]["common"],verify(root)["edit-after"]["common"]],interval_tests=tests.testsRun)))
if __name__=="__main__":main()
