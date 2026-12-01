"""One separate unscored invocation per CPU instrument checks actual mapped lib backing and affinity."""
from paths import *
import os,time
def main():
    expected=read(PREV/'BEFORE.json')['mapped_runtime_hashes']
    expected={Path(k).name:(str(Path(k).resolve()),v) for k,v in expected.items()}
    expected['libllama.so.0.8.0']=(str((PREV/'build/physical/libllama.so.0.8.0').resolve()),LLAMA)
    expected['libggml-base.so.0.28.0']=(str((PREV/'build/physical/libggml-base.so.0.28.0').resolve()),SCHED)
    env={'PATH':'/usr/bin:/bin','LANG':'C','LD_LIBRARY_PATH':':'.join(old_dirs()),'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':''}
    limit=read(E/'cpu-screen.json')['inventory']['limit'];reports={}
    for binary in ('cpu-probe','cpu-sections'):
        f=ROOT/binary
        proc=subprocess.Popen(['/usr/bin/numactl','--interleave=0,1','--physcpubind=0',str(f),'fresh',str(limit),'4'],env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        seen={};end=time.monotonic()+2;mask=None;pol=None
        while proc.poll() is None and time.monotonic()<end:
            try:
                p=Path('/proc')/str(proc.pid)
                if (p/'exe').resolve()!=f:continue
                for line in (p/'maps').read_text().splitlines():
                    cells=line.split(None,5)
                    if len(cells)!=6:continue
                    name=Path(cells[-1]).name
                    if name not in expected:continue
                    path,h=expected[name];stat=Path(path).stat()
                    assert cells[-1]==path and int(cells[4])==stat.st_ino
                    seen[name]=dict(path=path,sha256=h,inode=stat.st_ino)
                if set(seen)==set(expected):
                    mask=sorted(os.sched_getaffinity(proc.pid));pol={line.split()[1] for line in (p/'numa_maps').read_text().splitlines() if len(line.split())>=2}
                    break
            except FileNotFoundError:pass
            time.sleep(.001)
        assert proc.wait(timeout=10)==0 and set(seen)==set(expected) and mask==[0] and 'interleave:0-1' in pol
        assert all(sha(v['path'])==v['sha256'] for v in seen.values())
        reports[binary]=dict(binary_sha256=sha(f),arith=seen,affinity=mask,area_policies=sorted(pol))
    save(E/'cpu-providers.json',reports)
    print('confirmed CPU binaries, four mapped libraries, CPU0, interleave policy')
if __name__=='__main__':main()
