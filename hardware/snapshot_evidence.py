"""Repeat the local private image comparison using stored file bytes and corresponding processed IDs."""
from lab import *
import driver
from native import check_image_file, pack
import filecmp

def main():
    fixture=load(E/'inputs.json');ids=(fixture['prefix']+fixture['suffix'])[:1024]
    c=load(E/'image-comparisons.json');out={};paths=[]
    for name,group in c['images'].items():
        out[name]={}
        proofs=set()
        for mode,v in group.items():
            path=ROOT/'private-captured-images'/v['local_copy']
            paths.append(path)
            status=check_image_file(path,v['sha'],v['size'],tokens=pack(ids),limit=1048576)
            assert status['status']=='verified'
            chunks=[]
            with path.open('rb') as f:
                while chunk:=f.read(1<<20):chunks.append(hashlib.sha256(chunk).hexdigest())
            result=dict(bytes=path.stat().st_size,sha256=digest(path),blocks_1_MiB_sha256=chunks,
                        ids_sha256=hashlib.sha256(pack(ids)).hexdigest(),file_verified=status)
            out[name][mode]=result
            proofs.add((result['bytes'],result['sha256'],tuple(chunks)))
        assert len(proofs)==1
    assert len({p.stat().st_ino for p in paths})==len(paths)==6
    assert all(filecmp.cmp(paths[0],p,shallow=False) for p in paths[1:])
    save(E/'local-image-bytes.json',dict(by_case=out,distinct_files=6,all_six_byte_equal=True))
if __name__=='__main__':main()
