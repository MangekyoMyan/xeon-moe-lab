from paths import *
def main():
    prev=read(PREV/'BEFORE.json');lib=PREV/'build/physical/libllama.so.0.8.0';base=PREV/'build/physical/libggml-base.so.0.28.0'
    assert sha(lib)==LLAMA and sha(base)==SCHED
    cpu=next(Path(k) for k in prev['mapped_runtime_hashes'] if 'libggml-cpu.' in k)
    assert sha(cpu)==prev['mapped_runtime_hashes'][str(cpu)]
    cmd=['g++','-std=c++17','-O2','-march=ivybridge','-mtune=ivybridge','-I'+str(SRC/'src'),'-I'+str(SRC/'include'),'-I'+str(SRC/'ggml/include'),'-I'+str(SRC/'ggml/src'),
         str(ROOT/'cpu_probe.cpp'),str(lib),str(base),str(cpu),str(BUILDBASE/'bin/libggml.so.0.28.0'),'-Wl,-rpath-link,'+str(BUILDBASE/'bin'),'-o',str(ROOT/'cpu-probe')]
    subprocess.run(cmd,check=True)
    save(ROOT/'CPU_BUILD.json',dict(command=cmd,binary=sha(ROOT/'cpu-probe'),source=sha(ROOT/'cpu_probe.cpp'),libllama=LLAMA,ggml_base=SCHED,cpu=sha(cpu),graph_cpp=sha(SRC/'src/llama-graph.cpp')))
if __name__=='__main__':main()
