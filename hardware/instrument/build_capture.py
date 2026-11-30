from pathlib import Path
import subprocess,json,hashlib
d=Path(__file__).resolve().parent;b=d.parents[1];src=b/'deepseek41-bringup-20261101/source';base=b/'gpu-stream-20261103/runtime'
cmd=['g++','-std=c++17','-O2','-march=ivybridge','-fPIC','-shared','-Wall','-Wextra','-Werror',
     *['-I'+str(src/k) for k in ('include','src','ggml/include','ggml/src','vendor/nlohmann')],str(d/'capture.cpp'),'-L'+str(base),
     '-Wl,-rpath,'+str(base),'-l:libggml-base.so.0.28.0','-ldl','-o',str(d/'capture.so')]
subprocess.run(cmd,check=True);(d/'capture-build.json').write_text(json.dumps(dict(command=cmd,source=hashlib.sha256((d/'capture.cpp').read_bytes()).hexdigest(),library=hashlib.sha256((d/'capture.so').read_bytes()).hexdigest()),indent=2)+'\n')
