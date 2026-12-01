"""Reproduce the separate residency measurements; standard-fidelity CPU launch settings."""
from paths import *
import os
def main():
    cmd=read(ROOT/'CPU_BUILD.json')['command'][:];cmd[cmd.index(str(ROOT/'cpu_probe.cpp'))]=str(ROOT/'cpu_resident.cpp');cmd[-1]=str(ROOT/'cpu-resident')
    subprocess.run(cmd,check=True)
    env=dict(PATH='/usr/bin:/bin',LANG='C',LD_LIBRARY_PATH=':'.join(old_dirs()),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1')
    limit=read(E/'cpu-interleaved.json')['limit'];runs=[]
    for i in range(4):
        data=subprocess.check_output(['/usr/bin/numactl','--physcpubind=0','--interleave=0,1',str(ROOT/'cpu-resident'),str(limit)],env=env,text=True,timeout=15)
        rows={}
        for line in data.splitlines():
            phase,*v=line.split();r=dict(zip(('size_B','capacity_B','resident_buffer_pages','buffer_pages','rss_B','anon_B','mempolicy','nodemask','cpu','thp_disabled'),map(int,v),strict=True))
            assert (r['cpu'],r['mempolicy'],r['nodemask'],r['thp_disabled'])==(0,3,3,1);rows[phase]=r
        assert len(rows)==4 and rows['after_reset']['buffer_pages']==rows['after_reset']['resident_buffer_pages']
        runs.append(rows)
    save(E/'cpu-residency.json',dict(compile=cmd,binary=sha(ROOT/'cpu-resident'),runs=runs,method='smaps_rollup and mincore on the three original CPU buffers; release by their normal destructor'))
if __name__=='__main__':main()
