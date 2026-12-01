from lab import *
import shutil
import subprocess

def main():
    orig=OLD/'trace-hooks.cpp'
    cmd=load(OLD/'trace-hooks-build.json')
    cmd[cmd.index(str(orig)):cmd.index(str(orig))+1]=[str(ROOT/'trace-io.cpp'),str(ROOT/'host-phases.cpp')]
    src=LAB/'deepseek41-bringup-20261101/source'
    cmd.insert(1,'-I'+str(src/'ggml/src'));cmd[-1]=str(ROOT/'trace-hooks.so')
    subprocess.run(cmd,check=True)
    pr=LAB/'paired-experts-20261201/instrument'
    old=load(pr/'observer-build.json')
    old_text=(pr/'activity.cpp').read_text()
    mark='!checked(cuptiActivityRegisterTimestampCallback(clock_ns),"timestamp callback")'
    assert old_text.count(mark)==1
    (ROOT/'activity.cpp').write_text(old_text.replace(mark,'!checked(cuptiSetThreadIdType(CUPTI_ACTIVITY_THREAD_ID_TYPE_SYSTEM),"Linux TID for API correlation") ||\n           '+mark))
    cu=old['command'][:];cu[cu.index(str(pr/'activity.cpp'))]=str(ROOT/'activity.cpp');cu[-1]=str(ROOT/'activity.so')
    subprocess.run(cu,check=True)
    # Existing, separately-built quality observers. Their pinned code is unchanged.
    for n in ('shadow','abort-once'):
        f=ROOT/(n+'.so')
        if not f.exists():f.symlink_to(OLD/f.name)
        assert digest(OLD/(n+'.cpp'))==digest(OLD/'share/hardware'/(n+'.cpp'))
    save(ROOT/'OBSERVERS.json',dict(trace_compile=cmd,cupti_compile=cu,cupti_sdk_sha256=old.get('cupti'),providers={n:digest(ROOT/n) for n in ('trace-hooks.so','activity.so','shadow.so','abort-once.so')},
            source={n:digest(ROOT/n) for n in ('trace-io.cpp','host-phases.cpp','host-phases.hpp','activity.cpp')},cupti_thread_id='CUPTI_ACTIVITY_THREAD_ID_TYPE_SYSTEM'))
    print('dedicated observers linked')
if __name__=='__main__':main()
