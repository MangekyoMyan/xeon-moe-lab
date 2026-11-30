from pathlib import Path
import subprocess,hashlib,json
p=Path(__file__).resolve().parent;cuda=p.parents[1]/'v100-prep-20261024/cuda-12.9.2'
cmd=[str(cuda/'bin/nvcc'),'-std=c++17','-O2','-arch=sm_70','--allow-unsupported-compiler','-cudart','shared','-I'+str(cuda/'include'),
     '-L'+str(cuda/'lib'),'-Xlinker','-rpath','-Xlinker',str(cuda/'lib'),str(p/'positive.cu'),'-o',str(p/'positive')]
subprocess.run(cmd,check=True);(p/'positive-build.json').write_text(json.dumps(dict(command=cmd,sha256=hashlib.sha256((p/'positive').read_bytes()).hexdigest()),indent=2)+'\n')
