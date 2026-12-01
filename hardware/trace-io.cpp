// Capture the registered GGUF ranges and their actual ggml consumers, without a
// tensor readback. Bulk text output runs once, at exit, outside request timings.
#include "host-phases.hpp"
#include "llama.h"
#include "llama-batch.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>
#include <sys/syscall.h>
#include <unistd.h>
namespace fs=std::filesystem;
namespace {
struct Map {uintptr_t lo,hi; uint64_t off;std::string file;};
struct Weight {int layer,projection;};
struct Upload {
    uint64_t begin,end,relative,bytes,disk,stage;
    int file,buffer,thread;
    Weight weight;
};
struct Consumer {
    uint64_t begin,end,stage;
    int buffer,thread,submission;
    Weight weight;
};
struct Workspace {uint64_t begin,end,gpu,cpu;int rc;};
struct Data {
    fs::path dir;
    std::vector<Map> maps;
    std::map<ggml_backend_buffer_t,int> buffers;
    std::vector<Upload> uploads;
    std::vector<Consumer> ops;
    std::vector<Workspace> work;
    int submission=0;
};
Data *data=nullptr;
thread_local bool tracing=false;
thread_local int tid=-1;
constexpr const char *projections[]={"gate","up","down"};
uint64_t now(){return host_phases::now();}
void need(bool b){if(!b)std::abort();}
template<class Fn> Fn next(const char *name) {
    auto f=reinterpret_cast<Fn>(dlsym(RTLD_NEXT,name));need(f!=nullptr);return f;
}
bool weight(const char *name,Weight &w) {
    auto p=std::strstr(name,"blk.");if(!p)return false;
    p+=4;char *end=nullptr;long layer=std::strtol(p,&end,10);
    if(end==p || layer<0 || layer>=37 || std::strncmp(end,".ffn_",5))return false;
    end+=5;
    for(int i=0;i<3;i++) {
        size_t n=std::strlen(projections[i]);
        if(!std::strncmp(end,projections[i],n)&&!std::strncmp(end+n,"_exps.weight",12)){
            w={int(layer),i};return true;
        }
    }
    return false;
}
int buffer_id(ggml_backend_buffer_t b){
    auto found=data->buffers.find(b);if(found!=data->buffers.end())return found->second;
    int id=int(data->buffers.size()+1);data->buffers.emplace(b,id);return id;
}
uint64_t stage(ggml_tensor *t) {
    return reinterpret_cast<uintptr_t>(t->data)-reinterpret_cast<uintptr_t>(ggml_backend_buffer_get_base(t->buffer));
}
void flush(){
    if(!data)return;
    std::ofstream up(data->dir/"uploads.tsv"),op(data->dir/"consumers.tsv"),work(data->dir/"workspace.tsv");
    for(const auto &r:data->uploads)
        up<<r.begin<<' '<<r.end<<' '<<r.thread<<' '<<r.weight.layer<<' '<<projections[r.weight.projection]<<' '
          <<r.relative<<' '<<r.bytes<<' '<<data->maps[r.file].file<<' '<<r.disk<<' '<<r.buffer<<' '<<r.stage<<'\n';
    for(const auto &r:data->ops)
        op<<r.begin<<' '<<r.end<<' '<<r.thread<<' '<<r.submission<<' '<<r.weight.layer<<' '
          <<projections[r.weight.projection]<<' '<<r.buffer<<' '<<r.stage<<'\n';
    for(const auto&r:data->work)work<<r.begin<<' '<<r.end<<' '<<r.rc<<" CUDA0 "<<r.gpu<<" CPU "<<r.cpu<<'\n';
    up.close();op.close();work.close();need(bool(up)&&bool(op)&&bool(work));
}
void enable(const fs::path &dir){
    if(!data){
        data=new Data;data->dir=dir;data->uploads.reserve(120000);data->ops.reserve(2400);data->work.reserve(32);
        std::ifstream f("/proc/self/maps");std::string line;
        while(std::getline(f,line)){
            auto i=line.find('/');if(i==line.npos||line.find(".gguf",i)==line.npos)continue;
            unsigned long a,b,o;
            if(std::sscanf(line.c_str(),"%lx-%lx %*s %lx",&a,&b,&o)==3)
                data->maps.push_back({a,b,o,fs::path(line.substr(i)).filename().string()});
        }
        need(std::atexit(flush)==0 && !data->maps.empty());
    }
    tid=syscall(SYS_gettid);tracing=true;
}
}
extern "C" void ggml_backend_tensor_set_async(ggml_backend_t b,ggml_tensor *t,const void *src,size_t off,size_t size) {
    static auto f=next<decltype(&ggml_backend_tensor_set_async)>("ggml_backend_tensor_set_async");
    Weight w;
    if(!tracing || !weight(t->name,w)){f(b,t,src,off,size);return;}
    uintptr_t addr=reinterpret_cast<uintptr_t>(src);
    auto it=std::upper_bound(data->maps.begin(),data->maps.end(),addr,[](uintptr_t a,const Map&m){return a<m.lo;});
    need(it!=data->maps.begin());--it;
    need(addr>=it->lo && addr+size<=it->hi && t->buffer!=nullptr);
    int file=int(it-data->maps.begin());uint64_t disk=it->off+addr-it->lo;
    int buf=buffer_id(t->buffer);uint64_t dst=stage(t);
    auto a=now();f(b,t,src,off,size);auto z=now();
    data->uploads.push_back({a,z,off,size,disk,dst,file,buf,tid,w});
}
extern "C" ggml_status ggml_backend_graph_compute_async(ggml_backend_t b,ggml_cgraph *g) {
    static auto f=next<decltype(&ggml_backend_graph_compute_async)>("ggml_backend_graph_compute_async");
    if(!tracing || std::strcmp(ggml_backend_name(b),"CUDA0"))return f(b,g);
    size_t first=data->ops.size();int submission=++data->submission;
    for(int i=0;i<ggml_graph_n_nodes(g);i++) {
        auto *n=ggml_graph_node(g,i);Weight w;
        if(n->op==GGML_OP_MUL_MAT_ID && weight(n->src[0]->name,w)) {
            auto *t=n->src[0];need(t->buffer!=nullptr);
            data->ops.push_back({0,0,stage(t),buffer_id(t->buffer),tid,submission,w});
        }
    }
    if(data->ops.size()==first)return f(b,g);
    auto a=now();auto rc=f(b,g);auto z=now();need(rc==GGML_STATUS_SUCCESS);
    for(size_t i=first;i<data->ops.size();i++){data->ops[i].begin=a;data->ops[i].end=z;}
    return rc;
}
extern "C" ggml_status ggml_backend_sched_graph_compute_async(ggml_backend_sched_t s,ggml_cgraph *g) {
    static auto f=next<decltype(&ggml_backend_sched_graph_compute_async)>("ggml_backend_sched_graph_compute_async");
    if(!tracing)return f(s,g);
    auto a=now();auto rc=f(s,g);auto z=now();uint64_t gpu=0,cpu=0;
    for(int i=0;i<ggml_backend_sched_get_n_backends(s);i++) {
        auto *b=ggml_backend_sched_get_backend(s,i);auto size=ggml_backend_sched_get_buffer_size(s,b);
        if(!std::strcmp(ggml_backend_name(b),"CUDA0"))gpu=size;
        if(!std::strcmp(ggml_backend_name(b),"CPU"))cpu=size;
    }
    data->work.push_back({a,z,gpu,cpu,int(rc)});return rc;
}
extern "C" int32_t llama_process(llama_context *ctx,llama_process_type type,llama_batch_ext *batch) {
    static auto f=next<decltype(&llama_process)>("llama_process");
    const char *dir=std::getenv("X9_TRACE_DIR");
    if(data && dir && !tracing && fs::exists(fs::path(dir)/"export") && !fs::exists(fs::path(dir)/"exported")){
        flush();std::ofstream ok(fs::path(dir)/"exported");ok<<data->uploads.size()<<" "<<data->ops.size()<<"\n";
    }
    if(!dir||!batch||type!=LLAMA_PROCESS_TYPE_DECODE||batch->tokens.size()!=256||!fs::exists(fs::path(dir)/"armed.json"))return f(ctx,type,batch);
    int outputs=0;for(const auto &t:batch->tokens)outputs+=t.output;
    std::string mode;int first,diag;std::ifstream conf(fs::path(std::getenv("X9_PAIR_LAB"))/"control");conf>>mode>>first>>diag;
    need((mode=="A"||mode=="S"||mode=="U")&&outputs==1&&batch->tokens.back().output&&!diag&&batch->tokens.front().pos[0]==first);
    enable(dir);host_phases::begin();auto entered=now();auto rc=f(ctx,type,batch);auto submitted=now();tracing=false;
    const float *row=nullptr;
    if(!rc){row=llama_get_logits_ith(ctx,255);need(row && llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)))==129280);}
    host_phases::end(dir,mode.c_str(),first,rc,entered,submitted,now());
    if(row){std::ofstream out(fs::path(dir)/("last-"+mode+".f32"),std::ios::binary);out.write(reinterpret_cast<const char*>(row),129280*4);out.close();need(bool(out));}
    return rc;
}
