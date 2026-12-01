from pathlib import Path
import json,subprocess,hashlib
d=Path(__file__).resolve().parent;r=d.parent;b=r.parent;src=b/'deepseek41-bringup-20261101/source';sdk=b/'v100-prep-20261024/cuda-12.9.2'
v=json.loads((r/'BEFORE.json').read_bytes());dirs=[Path(k).parent for k in v['mapped_runtime_hashes'] if 'libggml-cuda' in k or 'libggml-base' in k]+[sdk/'lib',b/'deepseek41-bringup-20261101/build/bin']
cmd=['g++','-std=c++17','-O2','-march=ivybridge','-fno-fast-math','-Wno-unused-parameter','-pthread','-I'+str(sdk/'include'),
 *['-I'+str(src/n) for n in ('ggml/include','ggml/src','vendor/nlohmann')],str(d/'pair.cpp'),*['-L'+str(p) for p in dirs],
 '-Wl,-rpath,'+':'.join(map(str,dirs)),'-l:libggml-cuda.so.0.28.0','-l:libggml-base.so.0.28.0','-lcudart','-ldl','-o',str(d/'pair')]
subprocess.run(cmd,check=True);(d/'pair-build.json').write_text(json.dumps(dict(command=cmd,files={f:hashlib.sha256((d/f).read_bytes()).hexdigest() for f in ('pair.cpp','graphs.hpp','local_support.hpp','pair')}),indent=2)+'\n')
