// Pass through the real llama.cpp calls. Record its existing prefill/output-ready boundary.
#include "llama.h"
#include "llama-batch.h"
#include "ggml-backend.h"
#include "json.hpp"
#include <atomic>
#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <time.h>
#include <unistd.h>

namespace {
using json=nlohmann::json;
namespace fs=std::filesystem;
uint64_t stamp() { timespec t{};clock_gettime(CLOCK_MONOTONIC,&t);return uint64_t(t.tv_sec)*1000000000ULL+t.tv_nsec; }
template <class T> T next(const char *key) {
    auto fn=reinterpret_cast<T>(dlsym(RTLD_NEXT,key));
    if(!fn) {std::fprintf(stderr,"x9 cannot resolve %s\n",key);std::abort();} return fn;
}
struct PhysicalCall {
    uint64_t begin=0,returned=0;
    unsigned offset=0,count=0,outputs=0;
    int rc=0;
    std::vector<std::array<uint64_t,2>> submits;
};
struct Record {
    const fs::path dir;
    std::vector<int> ids,positions;
    std::vector<PhysicalCall> calls;
    std::atomic<llama_context*> awaiting{nullptr};
    std::atomic<bool> done{false};
    Record():dir(std::getenv("X9_TRACE_DIR")?std::getenv("X9_TRACE_DIR"):"") {
        ids.reserve(1024);positions.reserve(1024);calls.reserve(16);
    }
};
Record &record(){static Record *v=new Record;return *v;}
thread_local PhysicalCall *current=nullptr;
void write(const fs::path &p,const json &j) {
    const auto tmp=p.string()+".tmp";std::ofstream out(tmp);out<<j.dump()<<'\n';out.close();
    if(out) fs::rename(tmp,p);
}
}
extern "C" enum ggml_status ggml_backend_sched_graph_compute_async(ggml_backend_sched_t s,ggml_cgraph *g) {
    static auto real=next<decltype(&ggml_backend_sched_graph_compute_async)>("ggml_backend_sched_graph_compute_async");
    if(!current) return real(s,g);
    auto a=stamp();auto rc=real(s,g);auto b=stamp();current->submits.push_back({a,b});return rc;
}
extern "C" int32_t llama_process(llama_context *ctx,enum llama_process_type type,llama_batch_ext *batch) {
    static auto real=next<decltype(&llama_process)>("llama_process");
    auto &r=record();
    if(r.dir.empty()||r.done.load()||!batch||type!=LLAMA_PROCESS_TYPE_DECODE||!fs::exists(r.dir/"armed.json"))
        return real(ctx,type,batch);
    r.calls.emplace_back();auto &c=r.calls.back();
    c.offset=r.ids.size();c.count=batch->tokens.size();
    for(const auto &v:batch->tokens) {
        if(v.has_embd || v.seq_ids.size()!=1 || !v.seq_ids.count(0) || v.pos[0]!=98304+int(r.ids.size()) || r.ids.size()>=1024) {
            write(r.dir/"boundary-error.json",{{"reason","unexpected token or position before dispatch"},{"position",v.pos[0]},{"known",r.ids.size()}});
            return -1;
        }
        r.ids.push_back(v.id);r.positions.push_back(v.pos[0]);c.outputs+=v.output;
    }
    current=&c;c.begin=stamp();c.rc=real(ctx,type,batch);c.returned=stamp();current=nullptr;
    if(c.outputs && c.rc==0 && r.ids.size()==1024) r.awaiting.store(ctx,std::memory_order_release);
    return c.rc;
}
extern "C" void llama_synchronize(llama_context *ctx) {
    static auto real=next<decltype(&llama_synchronize)>("llama_synchronize");
    auto &r=record();
    if(!ctx || r.awaiting.load(std::memory_order_acquire)!=ctx) {real(ctx);return;}
    auto before=stamp();real(ctx);auto ready=stamp();
    if(r.done.exchange(true))return;
    json calls=json::array();
    for(const auto &c:r.calls) calls.push_back({{"start",c.begin},{"returned",c.returned},{"offset",c.offset},
                                    {"count",c.count},{"outputs",c.outputs},{"rc",c.rc},{"scheduler_submits",c.submits}});
    write(r.dir/"boundary.json",{{"lo",r.calls.front().begin},{"hi",ready},{"existing_sync_start",before},
                     {"ids",r.ids},{"positions",r.positions},{"calls",calls},{"pid",getpid()}});
}
