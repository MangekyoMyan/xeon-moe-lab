"""Reproduce the physical-layout baseline, then substitute only llama-context.cpp."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

R=Path(__file__).resolve().parent
lab=R.parent
engine=lab/'deepseek41-bringup-20261101'
old=lab/'checkpoint-v2-20261128/build-release'
out=R/'build/physical'
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def repl(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)
def build():
    out.mkdir(exist_ok=True,parents=True)
    for n in ('BUILD.json','libllama-server-impl.so'):
        f=R/'build'/n
        if not f.exists():f.symlink_to(old/n)
    original=engine/'source/src/llama-context.cpp'
    txt=original.read_text()
    txt=repl(txt,'// llama_context\n//','#include "pair-graph.hpp"\n\n// llama_context\n//')
    txt=repl(txt,'sched_new(max_nodes, cparams.pipeline_parallel);','sched_new(std::getenv("X9_PAIR_LAB") ? max_nodes*2 : max_nodes, cparams.pipeline_parallel);')
    txt=repl(txt,'int64_t n_tokens_prev  = 0;','int64_t n_tokens_prev  = 0;\n    const auto lab_control=pair7::control();')
    tag='const auto & ubatch = mctx->get_ubatch();\n\n        // count the outputs'
    txt=repl(txt,tag,'const auto & ubatch = mctx->get_ubatch();\n#include "pair-loop.inc"\n\n        // count the outputs')
    tag='// the slot maps of the MoE cache'
    txt=repl(txt,tag,'''if(pair7::active && pair7::layer_weight(src)) {
        pair7::active->upload(backend,src,dst,graph);
        return true;
    }
    '''+tag)
    txt=repl(txt,'auto * gf  = res->get_gf();\n\n    // the new graph parameters','''auto * gf  = res->get_gf();
    const auto pc = pair7::control();
    const bool inspect=pc.diagnostic && ubatch.n_tokens==128 &&
        (ubatch.pos[0]==pc.first || ubatch.pos[0]==pc.first+128);
    // the new graph parameters''')
    txt=repl(txt,'if (!graph_reuse_disable && gf_res_prev_active == res', 'if (!inspect && !graph_reuse_disable && gf_res_prev_active == res')
    txt=repl(txt,'        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {','''        if(inspect) {
            auto * id=ggml_graph_node(gf,pair7::index_of(gf,"ffn_moe_gate-7"))->src[2];
            ggml_set_output(id);
            if(id->view_src)ggml_set_output(id->view_src);
            ggml_set_output(ggml_graph_node(gf,pair7::index_of(gf,"ffn_out-7")));
        }
        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {''')
    txt=repl(txt,'    ret = GGML_STATUS_SUCCESS;\n\n    return res;', '''    if(inspect) {
        ggml_backend_sched_synchronize(sched.get());
        auto * t=ggml_graph_node(gf,pair7::index_of(gf,"ffn_out-7"));
        auto * ids=ggml_graph_node(gf,pair7::index_of(gf,"ffn_moe_gate-7"))->src[2];
        std::vector<char> joined(ggml_nbytes(t));
        std::vector<int32_t> wide(ggml_nbytes(ids)/4),ordered;
        ggml_backend_tensor_get(t,joined.data(),0,joined.size());
        ggml_backend_tensor_get(ids,wide.data(),0,wide.size()*4);
        for(int i=0;i<128;i++)for(int k=0;k<6;k++)ordered.push_back(wide[i*(ids->nb[1]/4)+k]);
        auto stem=pc.dir/("layer7-"+std::to_string(ubatch.pos[0]));
        pair7::binary(stem.string()+".f32",joined.data(),joined.size());
        pair7::binary(stem.string()+".ids",ordered.data(),ordered.size()*4);
        gf_res_prev_active=nullptr;
    }
    ret = GGML_STATUS_SUCCESS;

    return res;''')
    unit=out/'llama-context.cpp'
    unit.write_text(txt)
    cmds=json.loads((engine/'build/compile_commands.json').read_bytes())
    entry=next(x for x in cmds if x['file']==str(original))
    cmd=shlex.split(entry['command'])
    obj=out/'llama-context.cpp.o'
    cmd[cmd.index('-c')+1]=str(unit)
    cmd[cmd.index('-o')+1]=str(obj)
    cmd.insert(1,'-I'+str(R))
    p=json.loads((old/'physical/BUILD.json').read_bytes())
    lk=p['link'][:]
    dso=out/'libllama.so.0.8.0'
    base=out/'baseline-relinked.so'
    lk[lk.index('-o')+1]=str(base)
    subprocess.run(lk,cwd=engine/'build/src',check=True)
    assert sha(base)==p['library_sha256']
    subprocess.run(cmd,cwd=entry['directory'],check=True)
    lk[lk.index('-o')+1]=str(dso)
    lk[lk.index('CMakeFiles/llama.dir/llama-context.cpp.o')]=str(obj)
    subprocess.run(lk,cwd=engine/'build/src',check=True)
    for n in ('libllama.so','libllama.so.0'):
        f=out/n
        if not f.exists(): f.symlink_to(dso.name)
    rec=dict(base_sha256=p['base_sha256'],physical_base_sha256=sha(base),library_sha256=sha(dso),
        compile=cmd,link=lk,sources={str(x.name):sha(x) for x in (unit,R/'pair-loop.inc',R/'pair-graph.hpp',original) if x!=original},
        original_sha256=sha(original))
    (out/'BUILD.json').write_text(json.dumps(rec,indent=2)+'\n')
    print(rec['library_sha256'])
if __name__=='__main__':build()
