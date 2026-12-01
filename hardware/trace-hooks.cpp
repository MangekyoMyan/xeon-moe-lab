// CUPTI correlation windows for host code submitting the three exact routed FFN tensors.
#include "ggml.h"
#include "ggml-backend.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include <sys/syscall.h>
#include <unistd.h>
namespace {
namespace fs=std::filesystem;
struct Map {uintptr_t lo,hi;uint64_t off;std::string file;};
uint64_t ns(){return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();}
bool target(const char *name){std::string s=name;return s.find("blk.7.ffn_")!=s.npos && s.find("_exps.weight")!=s.npos;}
std::vector<Map> mappings(){
    std::vector<Map> out;std::string line;std::ifstream f("/proc/self/maps");
    while(std::getline(f,line)){auto pos=line.find('/');if(pos==line.npos||line.find(".gguf",pos)==line.npos)continue;
        unsigned long x,y,k;if(std::sscanf(line.c_str(),"%lx-%lx %*s %lx",&x,&y,&k)==3)
            out.push_back({x,y,k,fs::path(line.substr(pos)).filename()});}
    return out;
}
auto real(const char *s){void *f=dlsym(RTLD_NEXT,s);if(!f)std::abort();return f;}
}
extern "C" void ggml_backend_tensor_set_async(ggml_backend_t b,ggml_tensor *t,const void *src,size_t off,size_t size){
    static auto f=reinterpret_cast<decltype(&ggml_backend_tensor_set_async)>(real("ggml_backend_tensor_set_async"));
    const char *dir=std::getenv("X9_TRACE_DIR");
    if(!dir||!target(t->name)||!fs::exists(fs::path(dir)/"armed.json")){f(b,t,src,off,size);return;}
    static auto maps=mappings();
    auto addr=reinterpret_cast<uintptr_t>(src);
    auto start=ns();f(b,t,src,off,size);auto end=ns();
    std::ofstream log(fs::path(dir)/"uploads.tsv",std::ios::app);
    for(auto &m:maps)if(addr>=m.lo && addr+size<=m.hi){
        log<<start<<" "<<end<<" "<<syscall(SYS_gettid)<<" "<<t->name<<" "<<off<<" "<<size<<" "<<m.file<<" "<<m.off+addr-m.lo<<"\n";return;}
    log<<"unmapped "<<t->name<<"\n";
}
extern "C" ggml_status ggml_backend_graph_compute_async(ggml_backend_t b,ggml_cgraph *g) {
    static auto f=reinterpret_cast<decltype(&ggml_backend_graph_compute_async)>(real("ggml_backend_graph_compute_async"));
    const char *dir=std::getenv("X9_TRACE_DIR"); if(!dir)return f(b,g);
    std::vector<std::string> nodes;
    for(int i=0;i<ggml_graph_n_nodes(g);i++) {
        auto *n=ggml_graph_node(g,i);
        if(n->op==GGML_OP_MUL_MAT_ID && target(n->src[0]->name))nodes.emplace_back(n->name);
    }
    if(nodes.empty()||!fs::exists(fs::path(dir)/"armed.json"))return f(b,g);
    auto begin=ns();auto rc=f(b,g);auto end=ns();
    std::ofstream l(fs::path(dir)/"consumers.tsv",std::ios::app);
    l<<begin<<" "<<end<<" "<<syscall(SYS_gettid)<<" "<<int(rc);
    for(auto &n:nodes)l<<" "<<n;
    l<<"\n";return rc;
}
extern "C" ggml_status ggml_backend_sched_graph_compute_async(ggml_backend_sched_t s,ggml_cgraph *g) {
    static auto f=reinterpret_cast<decltype(&ggml_backend_sched_graph_compute_async)>(real("ggml_backend_sched_graph_compute_async"));
    const char *dir=std::getenv("X9_TRACE_DIR"); if(!dir||!fs::exists(fs::path(dir)/"armed.json"))return f(s,g);
    auto begin=ns();auto rc=f(s,g);auto end=ns();
    std::ofstream l(fs::path(dir)/"workspace.tsv",std::ios::app);l<<begin<<" "<<end<<" "<<int(rc);
    for(int i=0;i<ggml_backend_sched_get_n_backends(s);++i) {
        auto *b=ggml_backend_sched_get_backend(s,i);
        l<<" "<<ggml_backend_name(b)<<" "<<ggml_backend_sched_get_buffer_size(s,b);
    }
    l<<"\n";return rc;
}
#include "llama.h"
#include "llama-batch.h"
extern "C" int32_t llama_process(llama_context * ctx,llama_process_type type,llama_batch_ext * batch) {
    static auto f=reinterpret_cast<decltype(&llama_process)>(real("llama_process"));
    const char *dir=std::getenv("X9_TRACE_DIR");
    if(!dir||!batch||type!=LLAMA_PROCESS_TYPE_DECODE||batch->tokens.size()!=256||!fs::exists(fs::path(dir)/"armed.json"))
        return f(ctx,type,batch);
    int requested=0,at=-1;
    for(size_t i=0;i<batch->tokens.size();i++)if(batch->tokens[i].output){requested++;at=i;}
    std::string mode;int first,diag;
    std::ifstream conf(fs::path(std::getenv("X9_PAIR_LAB"))/"control");conf>>mode>>first>>diag;
    if((mode!="A"&&mode!="S"&&mode!="U")||requested!=1||at!=255||batch->tokens[0].pos[0]!=first||diag)std::abort();
    int rc=f(ctx,type,batch);
    if(!rc){
        auto *row=llama_get_logits_ith(ctx,at);
        if(!row||llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)))!=129280)std::abort();
        std::ofstream out(fs::path(dir)/("last-"+mode+".f32"),std::ios::binary);
        out.write(reinterpret_cast<const char*>(row),129280*4);
        out.close();if(!out)std::abort();
    }
    return rc;
}
