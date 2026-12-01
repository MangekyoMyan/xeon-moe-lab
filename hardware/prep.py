from lab import *
import os, subprocess, shutil, random, itertools
def main():
    opts=load(PRE/'OBSERVERS.json')
    for name in ('trace-io.cpp','host-phases.cpp','host-phases.hpp','activity.cpp'):
        shutil.copyfile(PRE/name,ROOT/name)
    for name in ('shadow.cpp','abort-once.cpp'):shutil.copyfile(OLD/name,ROOT/name)
    src=LAB/'deepseek41-bringup-20261101/source/src'; tree=ROOT/'build/src'
    def private(cmd):
        return [v.replace(str(PRE)+'/',str(ROOT)+'/').replace(str(OLD)+'/shadow.',str(ROOT)+'/shadow.').replace('-I'+str(src),'-I'+str(tree)) for v in cmd]
    trace=private(opts['trace_compile']);cu=private(opts['cupti_compile']);sh=private(load(OLD/'shadow-build.json'))
    ab=[v.replace('/shadow.', '/abort-once.') for v in sh]
    obs={}
    for key,cmd in [('trace-hooks.so',trace),('activity.so',cu),('shadow.so',sh),('abort-once.so',ab)]:
        subprocess.run(cmd,check=True);obs[key]=digest(ROOT/key)
    save(ROOT/'OBSERVERS.json',dict(trace_compile=trace,cupti_compile=cu,shadow_compile=sh,abort_compile=ab,providers=obs,
            source={n:digest(ROOT/n) for n in ('trace-io.cpp','host-phases.cpp','host-phases.hpp','activity.cpp','shadow.cpp','abort-once.cpp')},
            cupti_thread_id='CUPTI_ACTIVITY_THREAD_ID_TYPE_SYSTEM'))
    code=load(CPU/'CPU_BUILD.json')['command']
    test=[v.replace(str(CPU/'cpu_probe.cpp'),str(ROOT/'test_loan.cpp')).replace(str(CPU/'cpu-probe'),str(ROOT/'test-loan'))
          .replace(str(PRE/'build/physical'),str(PHYSICAL)).replace('-I'+str(src),'-I'+str(tree)) for v in code]
    subprocess.run(test,check=True)
    env=dict(os.environ,LD_LIBRARY_PATH=':'.join([str(PHYSICAL),*load(PRE/'BEFORE.json')['ld_library_path']]),CUDA_VISIBLE_DEVICES='')
    receipt=subprocess.check_output([str(ROOT/'test-loan')],text=True,env=env)
    save(E/'loan-unit.json',dict(compile=test,bin_sha256=digest(ROOT/'test-loan'),source=digest(ROOT/'test_loan.cpp'),stdout=receipt))
    for n in ('inputs.json','expert-headers.json','api-names.json'):shutil.copyfile(PRE/'evidence'/n,E/n)
    seed=20261202
    orders=list(itertools.permutations('AFR'));random.Random(seed).shuffle(orders)
    save(ROOT/'PLAN.json',dict(case='P639 + same 256 IDs, GPU thresholds 128/128, 24/24, one L7 pair',seed=seed,
       timing_orders=orders,warmup_order=list('AFR'),trace_order=['A1','F1','R1','R2','F2'],short_lengths=[1,127,128,129,255,256,257],
       primary='paired U_fresh minus U_retain in prefill ms',user_view='paired A minus U_retain in prefill, first visible and completion ms',
       libllama=digest(PHYSICAL/'libllama.so.0.8.0'),ggml_base=BASE_FIXED,observer_libraries=obs,
       protected={'ram_marks':8,'disk_images':14,'canonical_pos':98304},limits={'window_s':3600,'restore_reserve_s':245,'GPU_W':150,'fan_max_pct':70,'host_reserve_GiB':64}))
    print(receipt)
if __name__=='__main__':main()
