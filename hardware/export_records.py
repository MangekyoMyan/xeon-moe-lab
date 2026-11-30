"""Collect small scientific records and raw CUPTI data; permanent model weights stay on the machine."""
from pathlib import Path
import hashlib,json,gzip,shutil
R=Path(__file__).resolve().parent;E=R/'evidence'
def read(p):return json.loads(p.read_bytes())
def put(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def cp(src,dst):dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
def main():
    for kind in ('positive','timed','trace','confirm'):
        rec=E/f'last-local-{kind}.json'
        if not rec.exists():continue
        ref=read(rec);assert ref['child']==ref['rc']==0 and ref['status']=='exited'
        run=R/'local-runs'/ref['run'];folder=E/kind;folder.mkdir(exist_ok=True)
        for p in sorted((run/'results').iterdir()):
            if p.suffix=='.json' or (kind=='timed' and p.suffix=='.f32'):
                cp(p,folder/p.name)
        if kind in ('positive','trace'):
            raw=run/'activity'/'activity.bin'
            with raw.open('rb') as inp,(folder/'activity.bin.gz').open('wb') as out,gzip.GzipFile(filename='',mode='wb',fileobj=out,mtime=0) as g:
                shutil.copyfileobj(inp,g,2**20)
            for p in (run/'activity').glob('*.json'):cp(p,folder/p.name)
            meta=read(folder/'complete.json')
            assert meta['rows']*64==raw.stat().st_size and meta['dropped']==meta['errors']==meta['overflow']==0
            put(folder/'trace-file.json',dict(bytes=raw.stat().st_size,sha256=hashlib.sha256(raw.read_bytes()).hexdigest()))
    previous=R.parent/'prefill-trace-20261201/share/evidence'
    for file in ('trace-file.json','trace-complete.json','trace-boundary.json','expert-metadata.json','activity.bin.gz','api-names.json','input-control.json'):
        cp(previous/file,E/'previous-trace/evidence'/file)
if __name__=='__main__':main()
