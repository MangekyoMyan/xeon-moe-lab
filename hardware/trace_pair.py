"""Separate mechanism run for evaluated inputs. The timing comparisons use no injected collector."""
from experiment import *
import gzip
def wait(d,name,seconds=60):
    end=time.monotonic()+seconds
    while time.monotonic()<end:
        if (d/'failed.json').exists():raise RuntimeError(j(d/'failed.json'))
        if (d/name).exists():return j(d/name)
        time.sleep(.1)
    raise TimeoutError(name)
def run():
    assert (E/'quality-complete.json').exists()
    tag='trace-'+str(time.time_ns());run=R/'runs'/tag;d=run/'capture';pilot.private(run);pilot.private(d)
    orig=pilot.prefill.cfg_for
    def cfg(t):
        c=orig(t);c['environment'].update(X9_PAIR_LAB=str(run),X9_TRACE_DIR=str(d),CUDA_INJECTION64_PATH=str(PRIOR/'instrument/activity.so'),LD_PRELOAD=str(R/'trace-hooks.so'));return c
    with patch.object(pilot.prefill,'cfg_for',cfg),pilot.engine(R,R/'scratch-candidate-trace',run,geometry=G) as binding:
        ready=j(run/'READY.json'); put(E/(run.name+'-ready.json'),ready);n=Native(binding)
        for path in (PRIOR/'instrument/activity.so',R/'trace-hooks.so'):
            pilot.prefill.verify_backing(ready['pid'],{str(path):hashfile(path)})
        points={m:ready_prefix(n,run,m) for m in 'ASU'}
        wait(d,'loaded.json');(d/'start').touch();wait(d,'armed.json')
        try:
            for mode in 'ASU':request(n,run,mode,mode,prefix+tail[:256],P0,points[mode],count=1)
        finally:
            (d/'stop').touch(); c=wait(d,'complete.json')
            dest=E/'trace';dest.mkdir(exist_ok=True)
            for name in ('complete.json','armed.json','loaded.json','names.json','uploads.tsv','consumers.tsv','workspace.tsv'):
                if (d/name).exists():shutil.copyfile(d/name,dest/name)
            rows=[(d/('last-'+m+'.f32')).read_bytes() for m in 'ASU']
            assert len(rows[0])==129280*4 and all(x==rows[0] for x in rows)
            assert all(math.isfinite(x) for x in memoryview(rows[0]).cast('f'))
            for m in 'ASU':shutil.copyfile(d/('last-'+m+'.f32'),dest/('last-'+m+'.f32'))
            assert (d/'activity.bin').stat().st_size==64*c['rows'] and not any(c[v] for v in ('errors','overflow','dropped','dropped_before','unexpected'))
            with (d/'activity.bin').open('rb') as src,(dest/'activity.bin.gz').open('wb') as out,gzip.GzipFile(fileobj=out,filename='',mode='wb',compresslevel=4,mtime=0) as gz:
                shutil.copyfileobj(src,gz,1<<20)
            put(dest/'file.json',{'raw_sha256':hashfile(d/'activity.bin'),'compressed_sha256':hashfile(dest/'activity.bin.gz'),'run':tag})
