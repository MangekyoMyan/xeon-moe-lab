from pathlib import Path
import hashlib,json,subprocess
p=Path(__file__).resolve().parent;b=p.parents[1];sdk=b/'v100-prep-20261024/cuda-12.9.2';cu=b/'strata-tc-study-20261031/cupti/cuda_cupti-linux-x86_64-12.9.79-archive'
cmd=['g++','-std=c++17','-O2','-march=ivybridge','-fPIC','-shared','-Wall','-Wextra','-Werror','-pthread',
     '-I'+str(b/'deepseek41-bringup-20261101/source/vendor/nlohmann'),'-I'+str(sdk/'include'),'-I'+str(cu/'include'),
     str(p/'activity.cpp'),'-L'+str(cu/'lib'),'-Wl,-rpath,'+str(cu/'lib'),'-Wl,-z,defs','-lcupti','-o',str(p/'activity.so')]
subprocess.run(cmd,check=True)
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
(p/'observer-build.json').write_text(json.dumps(dict(command=cmd,source=sha(p/'activity.cpp'),library=sha(p/'activity.so'),cupti=sha(cu/'lib/libcupti.so.12'),
                             cuda_memory4_header=sha(cu/'include/cupti_activity.h')),indent=2)+'\n')
