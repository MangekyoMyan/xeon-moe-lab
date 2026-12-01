"""Keep raw samples, separately sourced FFN outputs and identified CUDA APIs in a portable directory."""
from fixture import *
import gzip,re
def main():
    for name in ('timed','trace','memory'):
        run=R/'local-runs'/j(E/f'last-{name}.json')['run'];h=j(run/'health.json')
        assert h['status']=='exited' and h['child_returncode']==0
        dst=E/name;dst.mkdir(exist_ok=True)
        for p in (run/'results').iterdir():
            if p.suffix=='.json' or (name=='timed' and p.suffix=='.f32'):
                shutil.copyfile(p,dst/p.name)
        if name!='timed':
            source=run/'activity'
            for n in ('loaded.json','armed.json','complete.json','names.json'):shutil.copyfile(source/n,dst/n)
            with (source/'activity.bin').open('rb') as f,(dst/'activity.bin.gz').open('wb') as out,gzip.GzipFile(filename='',mode='wb',fileobj=out,mtime=0) as gz:
                shutil.copyfileobj(f,gz,2**20)
            meta=j(dst/'complete.json');assert meta['row_bytes']*meta['rows']==(source/'activity.bin').stat().st_size
            assert meta['dropped']==meta['errors']==meta['overflow']==0 and not meta['unexpected']
            put(dst/'trace-file.json',dict(bytes=meta['rows']*meta['row_bytes'],raw_sha256=sha(source/'activity.bin'),compressed_sha256=sha(dst/'activity.bin.gz')))
    path=E/'trace';meta=j(path/'complete.json');rows=list(struct.iter_unpack('<8I4Q',gzip.decompress((path/'activity.bin.gz').read_bytes())))
    inc=R.parent/'strata-tc-study-20261031/cupti/cuda_cupti-linux-x86_64-12.9.79-archive/include'
    names={};hs={}
    for domain in ('runtime','driver'):
        p=inc/('cupti_'+domain+'_cbid.h');hs[p.name]=sha(p)
        labels={int(i):n for n,i in re.findall(rf'CUPTI_{domain.upper()}_TRACE_CBID_(\w+)\s*=\s*(\d+)',p.read_text())}
        names[domain]={str(i):labels.get(i,f'CBID-{i}') for i in sorted({r[1] for r in rows if r[0]==meta['types'][domain]})}
    put(E/'api-names.json',dict(names=names,headers=hs))
    print('exported',meta['rows'],'activity records')
if __name__=='__main__':main()
