"""On-host final audit on the real retained catalog, without doing inference or releasing pins."""
from study_common import *
from resident import ResidentImages

def main():
    src=read(E/"pins-before.json");v=workspace_status(P/"user-store",True);assert_pins_preserved(src,v)
    expected=read(E/"growth-mark.json")["mark"]["snapshot"];marks=[]
    for c in v["catalogs"]:
        root=Path(c["catalog"])
        with contextlib.closing(ro(root)) as db:
            images=ResidentImages(root,root/"images",db)
            for m in c["marks"]:
                hot_image=images.path(m["sha"]);disk=root/"images"/(m["sha"]+".slot")
                tokens=db.execute("SELECT tokens FROM snapshots WHERE id=?",(m["sid"],)).fetchone()[0]
                assert len(tokens)//4==m["position"] and hot_image.stat().st_dev!=disk.stat().st_dev
                assert m["ram_sha256_verified"] and m["ram_token_ids_verified"] and m["disk_sha256_verified"] and m["disk_token_ids_verified"]
                marks.append(dict(catalog=root.name,name=m["name"],sid=m["sid"],sha=m["sha"],bytes=m["bytes"],position=m["position"],
                      ram_pages=m["resident_pages"],all_pages=m["total_pages"],ram_device=hot_image.stat().st_dev,disk_device=disk.stat().st_dev,
                      ram_and_disk_checked=True,compatible=m["metadata_compatible"],swap_free=c["swap_free"]))
    assert len(marks)==sum(len(c['marks']) for c in src["catalogs"])+1 and any(m["sha"]==expected["image_sha256"] and m["position"]==65536 for m in marks)
    active_branch=active(LIVE);assert active_branch["name"]=="continue-65536" and active_branch["head"]==expected["id"]
    assert subprocess.check_output(["systemctl","is-active","llm-deepseek41-api.service"],text=True).strip()=="active"
    pre=read(E/"growth-budget.json")["prior_disk"];post=usage(LIVE)
    for group in ("blobs", "pinned"):
        old_images = {(d["sha"], d["bytes"]) for d in pre[group]}
        current_images = {(d["sha"], d["bytes"]) for d in post[group]}
        assert old_images <= current_images
    assert all(m["swap_free"] and m["compatible"] and m["all_pages"] == m["ram_pages"] for m in marks)
    put(E/"final-pins.json",dict(marks=marks,total_ram_bytes=v["resident_file_bytes"],disk=post,active_branch=active_branch["name"],
                                 active_sid=active_branch["head"],old_disk_blobs_preserved=True,service="active"))
    print(v["resident_file_bytes"],len(marks),active_branch["name"])
if __name__=="__main__":main()
