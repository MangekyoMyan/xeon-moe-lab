// Loaded only in the separate CUPTI run. Inference libraries and timing runs
// use their original entry points. No contents of model tensors are read here.
#include "host-phases.hpp"
#include "llama-kv-cache-dsv4.h"
#include "llama-model.h"
#include "llama-graph.h"
#include "llama-batch.h"
#include "ggml-backend.h"
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <fstream>
#include <sys/syscall.h>
#include <unistd.h>

namespace host_phases {
uint64_t now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
namespace {
struct Event {const char *name; int pos; uint64_t start,end;};
thread_local std::array<Event,96> rows;
thread_local unsigned used=0;
thread_local bool enabled=false;
void add(const char *name,int pos,uint64_t start,uint64_t stop) {
    if (used>=rows.size()) std::abort();
    rows[used++]={name,pos,start,stop};
}
}
void begin() {if(enabled)std::abort(); used=0; enabled=true;}
void end(const std::filesystem::path &dir,const char *mode,int first,int rc,
         uint64_t entered,uint64_t submitted,uint64_t output_ready) {
    enabled=false;
    std::ofstream out(dir/"host-phases.tsv",std::ios::app);
    const long tid=syscall(SYS_gettid);
    auto line=[&](const char *n,int p,uint64_t a,uint64_t b) {
        out<<entered<<' '<<mode<<' '<<rc<<' '<<tid<<' '<<n<<' '<<p<<' '<<a<<' '<<b<<'\n';
    };
    line("native_process",first,entered,submitted);
    line("output_ready",first,submitted,output_ready);
    for(unsigned i=0;i<used;i++) line(rows[i].name,rows[i].pos,rows[i].start,rows[i].end);
    out.close();if(!out)std::abort();
}
}
namespace {
template<class Fn> Fn next_function(const char *name) {
    auto f=reinterpret_cast<Fn>(dlsym(RTLD_NEXT,name));
    if(!f)std::abort();
    return f;
}
}
bool llama_kv_cache_dsv4_context::apply() {
    static auto f=next_function<bool(*)(llama_kv_cache_dsv4_context*)>("_ZN27llama_kv_cache_dsv4_context5applyEv");
    if(!host_phases::enabled)return f(this);
    // The same virtual entry can also apply a maintenance-only context with no token batch.
    int pos=-1;
    if(i_next<ubatches.size() && ubatches[i_next].n_tokens && ubatches[i_next].pos)
        pos=ubatches[i_next].pos[0];
    auto a=host_phases::now();
    bool ok=f(this);
    host_phases::add("apply",pos,a,host_phases::now());return ok;
}
ggml_cgraph *llama_model::build_graph(const llm_graph_params &p) const {
    static auto f=next_function<ggml_cgraph*(*)(const llama_model*,const llm_graph_params&)>("_ZNK11llama_model11build_graphERK16llm_graph_params");
    if(!host_phases::enabled)return f(this,p);
    auto a=host_phases::now();auto *g=f(this,p);
    host_phases::add("build",p.ubatch.pos && p.ubatch.n_tokens ? p.ubatch.pos[0] : -1,a,host_phases::now());return g;
}
void llm_graph_result::set_inputs(const llama_ubatch *u) {
    static auto f=next_function<void(*)(llm_graph_result*,const llama_ubatch*)>("_ZN16llm_graph_result10set_inputsEPK12llama_ubatch");
    if(!host_phases::enabled){f(this,u);return;}
    auto a=host_phases::now();f(this,u);host_phases::add("set_inputs",u && u->pos && u->n_tokens ? u->pos[0] : -1,a,host_phases::now());
}
extern "C" bool ggml_backend_sched_alloc_graph(ggml_backend_sched_t sched,ggml_cgraph *graph) {
    static auto f=next_function<decltype(&ggml_backend_sched_alloc_graph)>("ggml_backend_sched_alloc_graph");
    if(!host_phases::enabled)return f(sched,graph);
    auto a=host_phases::now();bool ok=f(sched,graph);host_phases::add("alloc",-1,a,host_phases::now());return ok;
}
