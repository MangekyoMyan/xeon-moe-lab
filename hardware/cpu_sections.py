"""Time four sections of the exact pinned reset source in a separate CPU-only executable."""
from paths import *
import os, resource, statistics, time

def build():
    source=SRC/'src/llama-graph.cpp'
    assert sha(source)=='d72fa58939970f16372d36e1a401986a7b44ad1569973080467191933f9b5c74'
    s=source.read_text()
    body=s[s.index('void llm_graph_result::reset() {'):s.index('void llm_graph_result::set_inputs(')]
    (ROOT/'stock-reset.cpp.txt').write_text(body)
    body=body.replace('void llm_graph_result::reset() {','void llm_graph_result::reset() {\n    ticks[0]=measure();')
    for needle,index in [('    buf_compute_meta.resize(',1),('    ggml_init_params params = {',2),('    gf = ggml_new_graph_custom(',3)]:
        assert body.count(needle)==1
        body=body.replace(needle,f'    ticks[{index}]=measure();\n'+needle)
    assert body.endswith('}\n\n');body=body[:-3]+'    ticks[4]=measure();\n}\n'
    # The constructor in the original libllama calls this definition via its normal PLT.
    main=(ROOT/'cpu_probe.cpp').read_text()
    preamble=main[:main.index('static void quiet(')]
    diag=preamble+'static std::array<Sample,5> ticks;\n'+body+'''
static void emit_sections(int rep,int slot,const llm_graph_result &r) {
    const char *names[]={"logical_state","resize_bytes","ggml_init_and_replace","empty_graph"};
    need(ticks[0].w && ticks[4].w>=ticks[0].w);
    for(int j=0;j<4;j++)emit(rep,slot,names[j],ticks[j],ticks[j+1],r.buf_compute_meta.size(),r.buf_compute_meta.capacity(),r.max_nodes);
}
'''
    main=main[main.index('static void quiet('):].replace('auto a=measure();bool existing=bool(objs[slot]);','ticks={};auto a=measure();bool existing=bool(objs[slot]);').replace('emit(rep,slot,existing?"reset":"construct",a,b,res.buf_compute_meta.size(),res.buf_compute_meta.capacity(),limit);','emit(rep,slot,existing?"reset":"construct",a,b,res.buf_compute_meta.size(),res.buf_compute_meta.capacity(),limit);\n            emit_sections(rep,slot,res);')
    p=ROOT/'cpu_reset_sections.cpp';p.write_text(diag+main)
    cmd=read(ROOT/'CPU_BUILD.json')['command'][:];cmd[cmd.index(str(ROOT/'cpu_probe.cpp'))]=str(p)
    cmd.insert(1,'-Wl,--export-dynamic');cmd[-1]=str(ROOT/'cpu-sections')
    subprocess.run(cmd,check=True)
    save(ROOT/'CPU_SECTIONS_BUILD.json',dict(compile=cmd,binary_sha256=sha(ROOT/'cpu-sections'),instrumented_source_sha256=sha(p),original_sha256=sha(source),unchanged_extracted_reset_sha256=sha(ROOT/'stock-reset.cpp.txt')))
def run():
    orig=read(E/'cpu-screen.json');limit=orig['inventory']['limit']
    def restricted():
        resource.setrlimit(resource.RLIMIT_DATA,(700*1024**2,700*1024**2));resource.setrlimit(resource.RLIMIT_CORE,(0,0));os.nice(8)
    env={'PATH':'/usr/bin:/bin','LANG':'C','LD_LIBRARY_PATH':':'.join(old_dirs()),'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
    order=('fresh','reset','reset','fresh','reset','fresh','fresh','reset')
    cases=[]
    for instrument,program in [(False,'cpu-probe'),(True,'cpu-sections')]:
        for block,mode in enumerate(order):
            cmd=['/usr/bin/numactl','--physcpubind=0','--interleave=0,1',str(ROOT/program),mode,str(limit),'12']
            r=subprocess.run(cmd,env=env,preexec_fn=restricted,timeout=30,capture_output=True,text=True)
            if r.returncode:raise RuntimeError(f'{program} exited {r.returncode}: {r.stderr[:550]}')
            rows=[]
            for s in r.stdout.splitlines():
                rep,slot,op,wall,cpu,mi,ma,sz,cap,n=s.split()
                rows.append(dict(rep=int(rep),slot=int(slot),op=op,wall_ns=int(wall),cpu_ns=int(cpu),minor=int(mi),major=int(ma),bytes=int(sz),capacity=int(cap),limit=int(n)))
            assert len([v for v in rows if v['op'] in ('construct','reset')])==36
            if instrument:assert len([v for v in rows if v['op']=='resize_bytes'])==36
            cases.append(dict(detailed=instrument,mode=mode,block=block,rows=rows))
    out=dict(source='linked CPU function plus a separate section-instrumented copy of the same reset implementation',limit=limit,
             cpu=0,policy='interleave nodes 0 and 1, THP disabled',process_order=order,per_process_repetitions=12,weight_payload_allocated=False,
             actual_library_sha256=LLAMA,library_paths=old_dirs(),cases=cases)
    save(E/'cpu-interleaved.json',out)
    print('completed',len(cases),'independent processes with 12 triples each')
if __name__=='__main__':
    if sys.argv[1]=='build':build()
    else:run()
