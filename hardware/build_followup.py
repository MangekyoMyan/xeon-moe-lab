"""Make an isolated scheduler to test the first streamed expert after the pair, with fallback attribution."""
from constants import *
import subprocess,os
def main():
    root=R/'next';out=root/'build/physical';out.mkdir(parents=True,exist_ok=True)
    for dst,source in [(root/'BEFORE.json',R/'BEFORE.json'),(root/'build/BUILD.json',(R/'build/BUILD.json').resolve()),(root/'build/libllama-server-impl.so',(R/'build/libllama-server-impl.so').resolve())]:
        if not dst.exists():dst.symlink_to(source)
    for n in ('libllama.so.0.8.0','libllama.so.0','libllama.so','BUILD.json'):
        if not (out/n).exists():(out/n).symlink_to((R/'build/physical'/n).resolve())
    rec=j(R/'build/physical/SCHEDULER.json');s=(R/'build/physical/ggml-backend.cpp').read_text()
    anchor='int cur_backend_id = split->backend_id;'
    assert s.count(anchor)==1
    s=s.replace(anchor,anchor+'''
        bool after_target = false;
        bool use_boundary = false;
        if(const char *path=getenv("X9_PAIR_NEXT_CONTROL")) {
            if(FILE *f=fopen(path,"r")) {use_boundary=fgetc(f)=='1';fclose(f);}
        }
''')
    key='bool need_new_split = pair_first && i > split->i_start;'
    assert s.count(key)==1
    s=s.replace(key,'''if (pair_first && strcmp(node->name,"ffn_moe_down-7.pair0")==0) after_target=true;
            const bool next_gate = after_target && node->op==GGML_OP_MUL_MAT_ID && strcmp(node->name,"ffn_moe_gate-8")==0;
            if(next_gate) after_target=false;
            bool need_new_split = (pair_first || (next_gate && use_boundary)) && i>split->i_start;''')
    key="// try async copy, but if not possible, we can still use a sync copy"
    assert s.count(key)==1
    s=s.replace(key,'''if (const char * path=getenv("X9_PAIR_FALLBACK_LOG")) {
        if(ggml_backend_sched_is_host_weight(input) && strstr(input->name,"_exps.weight")) {
            if(FILE * f=fopen(path,"a")) {
                fprintf(f, "%lld %s %zu %s %d\\n", (long long)ggml_time_us(),input->name,
                       ggml_nbytes(input),split->graph.n_nodes?split->graph.nodes[0]->name:"empty",split->graph.n_nodes);
                fclose(f);
            }
        }
    }
    '''+key)
    unit=out/'ggml-backend.cpp';unit.write_text(s)
    cmd=rec['compile'][:];cmd[cmd.index('-c')+1]=str(unit);obj=out/'ggml-backend.cpp.o';cmd[cmd.index('-o')+1]=str(obj)
    lk=rec['link'][:];lk[lk.index(str(R/'build/physical/ggml-backend.cpp.o'))]=str(obj)
    lib=out/'libggml-base.so.0.28.0';lk[lk.index('-o')+1]=str(lib)
    cwd=LAB/'deepseek41-bringup-20261101/build/ggml/src'
    subprocess.run(cmd,check=True,cwd=cwd);subprocess.run(lk,check=True,cwd=cwd)
    for n in ('libggml-base.so','libggml-base.so.0'):
        if not (out/n).exists():(out/n).symlink_to(lib.name)
    put(out/'SCHEDULER.json',dict(deployed=rec['deployed'],previous=rec['sha256'],source_base=rec['source_private'],source_private=hashfile(unit),sha256=hashfile(lib),compile=cmd,link=lk))
    print(hashfile(lib))
if __name__=='__main__':main()
