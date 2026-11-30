"""Build a host CUPTI observer and a tiny CUDA device-only smoke test from the installed SDK."""
from pathlib import Path
import hashlib,json,subprocess
D=Path(__file__).resolve().parent;lab=D.parents[1]
cuda=lab/'v100-prep-20261024/cuda-12.9.2'
cupti=lab/'strata-tc-study-20261031/cupti/cuda_cupti-linux-x86_64-12.9.79-archive'
engine=lab/'deepseek41-bringup-20261101/source'
def digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
base=['/usr/bin/g++','-std=c++17','-O2','-march=ivybridge','-fPIC','-shared','-Wall','-Wextra','-Werror','-pthread',f'-I{engine}/vendor/nlohmann']
commands=[
    [*base,f'-I{cupti}/include',f'-I{cuda}/include','activity.cpp',f'-L{cupti}/lib',f'-Wl,-rpath,{cupti}/lib','-Wl,-z,defs','-lcupti','-o','activity.so'],
    [*base,f'-I{engine}/include',f'-I{engine}/src',f'-I{engine}/ggml/include',f'-I{engine}/ggml/src','boundary.cpp','-Wl,-z,defs','-ldl','-o','boundary.so'],
    [str(cuda/'bin/nvcc'),'-std=c++17','-O2','-arch=sm_70','--allow-unsupported-compiler','-cudart','shared',
     '-I'+str(cuda/'include'),'-L'+str(cuda/'lib'),'-Xlinker','-rpath','-Xlinker',str(cuda/'lib'),'smoke.cu','-o','smoke']]
if __name__=='__main__':
    for cmd in commands:subprocess.run(cmd,cwd=D,check=True)
    hashes={n:digest(D/n) for n in ('activity.cpp','activity.so','boundary.cpp','boundary.so','smoke.cu','smoke','build.py')}
    libs={str(k.resolve()):digest(k) for k in (cupti/'lib/libcupti.so.12',cuda/'lib/libcudart.so.12',cupti/'include/cupti_activity.h')}
    (D/'BUILD.json').write_text(json.dumps(dict(commands=commands,hashes=hashes,sdk=libs),indent=2)+'\n')
