"""Read-only inventory of physical images, their catalog owners and evaluated prefix IDs."""
from study_common import *
from native import check_image_file

def inventory():
    result = {}
    for c in read(E/"initial-pins.json")["catalogs"]:
        root = Path(c["catalog"])
        with contextlib.closing(ro(root)) as db:
            blobs = []
            for x in db.execute("SELECT * FROM blobs ORDER BY sha"):
                blob = dict(x)
                pts = list(db.execute(
                    "SELECT id,tokens,compat FROM snapshots WHERE sha=? UNION ALL SELECT id,tokens,compat FROM anchors WHERE sha=?",
                    (x["sha"],x["sha"])))
                blob["positions"] = [len(p["tokens"])//4 for p in pts]
                if x["resident"]:
                    file = root/"images"/(x["sha"]+".slot")
                    if not pts:
                        assert file.stat().st_size == x["bytes"] and digest(file) == x["sha"]
                    for p in pts:
                        assert check_image_file(file,x["sha"],x["bytes"],tokens=p["tokens"],limit=len(p["tokens"])//4)["status"]=="verified"
                blobs.append(blob)
            branches = []
            for b in db.execute("SELECT * FROM branches ORDER BY name"):
                branches.append({**{k:b[k] for k in ("id","name","head","base","origin","pin")}, "processed":len(b["tokens"])//4,
                                 "ids_sha256":hashlib.sha256(b["tokens"]).hexdigest()})
            marks = [dict(x) for x in db.execute("SELECT * FROM marks ORDER BY name")]
            result[str(root)]=dict(blobs=blobs,branches=branches,marks=marks,usage=usage(root),compat=db.execute("SELECT compat FROM control").fetchone()[0])
    return result

if __name__=="__main__":
    dest=E/(sys.argv[1]+".json")
    assert not dest.exists()
    put(dest, inventory())
