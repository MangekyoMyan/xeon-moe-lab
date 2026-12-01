// Exercise the exact exported llm_graph_result constructor/reset on one Xeon thread.
// This program constructs no inference context or tensors backed by model weights.
#include "llama-graph.h"
#include "llama-model.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <memory>
#include <new>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>
static void need(bool b){if(!b)std::abort();}
struct Sample{uint64_t w,c;long mi,ma;};
static uint64_t tick(clockid_t clock){timespec t{};need(clock_gettime(clock,&t)==0);return uint64_t(t.tv_sec)*1000000000+t.tv_nsec;}
static Sample measure(){rusage r{};need(!getrusage(RUSAGE_THREAD,&r));return {tick(CLOCK_MONOTONIC),tick(CLOCK_THREAD_CPUTIME_ID),r.ru_minflt,r.ru_majflt};}
static void emit(int rep,int slot,const char *op,const Sample&a,const Sample&b,size_t bytes,size_t capacity,int64_t limit){
    std::printf("%d %d %s %lu %lu %ld %ld %zu %zu %ld\n",rep,slot,op,b.w-a.w,b.c-a.c,b.mi-a.mi,b.ma-a.ma,bytes,capacity,long(limit));
}
static void quiet(ggml_log_level,const char *,void*){}
int main(int argc,char **argv){
    need(argc>=3);
    // Same THP policy as the deployment launcher; one thread and no device backend initialization.
    need(prctl(PR_SET_THP_DISABLE,1,0,0,0)==0);
    if(!std::strcmp(argv[1],"inventory")){
        llama_log_set(quiet,nullptr);
        ggml_backend_register(ggml_backend_cpu_reg());
        ggml_backend_dev_t no_accelerators[]={nullptr};
        auto params=llama_model_default_params();params.devices=no_accelerators;params.n_gpu_layers=0;
        params.use_extra_bufts=false;params.no_host=true;params.no_alloc=true;
        params.load_mode=LLAMA_LOAD_MODE_NONE;params.lazy_mode=LLAMA_LAZY_MODE_OFF;
        auto *model=llama_model_load_from_file(argv[2],params);need(model);
        bool no_payload=true;
        for(const auto &item:model->tensors_by_name)no_payload &= item.second->data==nullptr;
        need(no_payload&&model->arch==LLM_ARCH_DEEPSEEK41);
        std::printf("%zu %zu %u\n",model->n_tensors(),model->n_devices(),unsigned(no_payload));
        llama_model_free(model);return 0;
    }
    need(argc==4);const bool reuse=!std::strcmp(argv[1],"reset");
    need(reuse||!std::strcmp(argv[1],"fresh"));
    const long n=std::strtol(argv[2],nullptr,10);const int count=std::atoi(argv[3]);need(n>0&&n<=100000&&count>=2&&count<=100);
    std::array<std::unique_ptr<llm_graph_result>,3> objs;
    // Buffer the output so file writes never occur between the boundary clocks.
    std::setvbuf(stdout,nullptr,_IOFBF,1u<<20);
    for(int rep=0;rep<count;rep++) {
        for(int slot=0;slot<3;slot++){
            auto limit=n*(slot==2?2:1);
            auto a=measure();bool existing=bool(objs[slot]);
            if(existing)objs[slot]->reset();else objs[slot]=std::make_unique<llm_graph_result>(limit);
            auto b=measure();auto &res=*objs[slot];
            need(res.get_max_nodes()==limit&&ggml_graph_n_nodes(res.get_gf())==0);
            need(res.buf_compute_meta.size()==ggml_tensor_overhead()*limit+ggml_graph_overhead_custom(limit,false));
            need(!res.t_logits&&!res.t_embd&&res.inputs.empty());
            emit(rep,slot,existing?"reset":"construct",a,b,res.buf_compute_meta.size(),res.buf_compute_meta.capacity(),limit);
        }
        if(!reuse||rep==count-1){
            for(int slot=2;slot>=0;slot--){
                auto limit=objs[slot]->get_max_nodes();auto size=objs[slot]->buf_compute_meta.size();auto cap=objs[slot]->buf_compute_meta.capacity();
                auto a=measure();objs[slot].reset();auto b=measure();emit(rep,slot,"destroy",a,b,size,cap,limit);
            }
        }
    }
    return std::ferror(stdout)!=0;
}
