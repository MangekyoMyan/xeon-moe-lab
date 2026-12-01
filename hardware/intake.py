"""Verify the returned analysis against the published tree and recompute both replays."""
from pathlib import Path
from zipfile import ZipFile
import hashlib, json, subprocess, sys
R=Path(__file__).resolve().parent
CPU=R.parent/'pair-meta-20261202'
target='77045d4304947a49ac0fcc62ed68e8dbbc169a54'
def sha(b):return hashlib.sha256(b).hexdigest()
def run():
    a=Path(sys.argv[1]);zdir=R/'review';source=CPU/'share-cpu'
    with ZipFile(a) as z:
        assert z.testzip() is None
        manifest=json.loads(z.read('audit_manifest.json'))
        assert len(z.namelist())==len(set(z.namelist())) and set(z.namelist())=={'audit_manifest.json',*manifest}
        for n in z.namelist():
            assert n==Path(n).name and len(z.read(n))<100000
            b=z.read(n)
            if n in manifest:assert manifest[n]=={'bytes':len(b),'sha256':sha(b)}
            (zdir/n).write_bytes(b)
    meta=json.loads((zdir/'source-validation.json').read_bytes())
    assert target==meta['commit']==subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
    tree={}
    for entry in filter(None,subprocess.check_output(['git','-C',str(source),'ls-tree','-rlz',target]).split(b'\0')):
        head,name=entry.split(b'\t');_,kind,oid,size=head.split()
        assert kind==b'blob'
        tree[name.decode()]=(int(size),oid.decode())
    original=CPU/'xeon-pair-meta-cpu-20261202.zip'
    assert len(tree)==36 and sha(original.read_bytes())==meta['archive_sha256']
    with ZipFile(original) as z:
        seen=set()
        for f in z.infolist():
            if f.is_dir():continue
            n=f.filename.split('/',1)[1];b=z.read(f)
            assert n not in seen and tree[n]==(len(b),hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest())
            assert (source/n).read_bytes()==b
            seen.add(n)
        assert seen==set(tree)
    pub=subprocess.check_output([sys.executable,'-B','offline.py'],cwd=source)
    assert json.loads(pub)==json.loads((zdir/'official-offline-replay.log').read_bytes())
    ind=subprocess.check_output([sys.executable,'-I','-B',str(zdir/'audit_cpu.py'),str(source)])
    assert ind==(zdir/'measurements.json').read_bytes()
    info={'commit':target,'original_zip_sha256':sha(original.read_bytes()),'returned_zip_sha256':sha(a.read_bytes()),'git_blobs':len(tree),'manifest_entries':35,'independent_bytes':len(ind),'independent_sha256':sha(ind),'official_replay':json.loads(pub)}
    (R/'evidence/intake.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info)
if __name__=='__main__':run()
