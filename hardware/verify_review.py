"""Check the returned independent analyses against the exact public tree and trace bundle."""
import hashlib, json, pathlib, subprocess, sys, zipfile
ROOT=pathlib.Path(__file__).resolve().parent
PREV=ROOT.parent/'pair-fixed-acceptance-20261202'
E=ROOT/'evidence'
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def j(path):return json.loads(path.read_bytes())
def main():
    rev=ROOT/'review';src=PREV/'share';publication=j(PREV/'SHARING.json')
    m=j(rev/'audit_manifest.json');ref=j(rev/'source-validation.json');expected=j(rev/'verification.json')
    commit=m['target_commit']
    assert commit==ref['commit']==publication['commit']==subprocess.check_output(['git','-C',str(src),'rev-parse','HEAD'],text=True).strip()
    arc=PREV/'xeon-fixed-pair-acceptance-20261202.zip'
    assert digest(arc)==m['source_archive_sha256']==ref['archive_sha256']==publication['zip_sha256']
    tree={}
    for line in filter(None,subprocess.check_output(['git','-C',str(src),'ls-tree','-rlz',commit]).split(b'\0')):
        head,n=line.split(b'\t',1);_,kind,oid,length=head.split();assert kind==b'blob'
        tree[n.decode()]=(int(length),oid.decode())
    assert len(tree)==392 and set(tree)=={row['path'] for row in ref['files']}
    with zipfile.ZipFile(arc) as z:
        assert z.testzip() is None
        seen=set()
        for entry in z.infolist():
            if entry.is_dir():continue
            n=entry.filename.split('/',1)[1];b=z.read(entry);oid=hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
            assert n not in seen and tree[n]==(len(b),oid) and (src/n).read_bytes()==b
            seen.add(n)
        assert seen==set(tree)
    cpp=ROOT.parent/'deepseek41-bringup-20261101/source/src/llama-graph.cpp'
    cpp_ref=j(rev/'constructor-source-validation.json')
    assert digest(cpp)==cpp_ref['source_sha256'] and subprocess.check_output(['git','hash-object',str(cpp)],text=True).strip()==cpp_ref['source_git_blob_sha1']
    result=subprocess.check_output([sys.executable,'-B',str(src/'offline.py'),str(src)],cwd=src)
    assert json.loads(result)==expected['official_cpu_replay']==publication['anonymous_replay']
    checks={}
    for name,out,orig in [('audit.py','recomputed-review.json','measurements.json'),('audit_placement.py','recomputed-placement.json','placement.json')]:
        raw=subprocess.check_output([sys.executable,'-I','-B',str(rev/name),str(src)])
        assert raw==(rev/orig).read_bytes(),name
        (E/out).write_bytes(raw);checks[name]=dict(output_sha256=hashlib.sha256(raw).hexdigest(),byte_equal=True)
    summary=dict(target=commit,review_zip_sha256='72144c06a72ff8b381c85b647429f9d0aff325c6985689c609be109f1f97313e',verified_git_blobs=len(tree),
                 publisher_replay=json.loads(result),independent_replays=checks,constructor_source_sha256=digest(cpp))
    (E/'review-verified.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('matched',len(tree),'Git blobs and two independent result files',flush=True)
if __name__=='__main__':main()
