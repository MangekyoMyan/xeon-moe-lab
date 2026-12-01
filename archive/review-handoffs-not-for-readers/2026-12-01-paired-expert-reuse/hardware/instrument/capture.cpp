// Diagnostic only: one physical prefill, eight microbatches, one FFN layer.
#include "llama.h"
#include "llama-batch.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "json.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
using json=nlohmann::json;
namespace fs=std::filesystem;
namespace {
template<class T> T next(const char *key){auto f=reinterpret_cast<T>(dlsym(RTLD_NEXT,key));if(!f)std::abort();return f;}
uint64_t stamp(){timespec t{};clock_gettime(CLOCK_MONOTONIC,&t);return uint64_t(t.tv_sec)*1000000000+t.tv_nsec;}
struct Map {uintptr_t lo,hi;uint64_t off;std::string file;};
struct Pending {const ggml_tensor *t=nullptr;void *host=nullptr;size_t bytes=0;ggml_backend_t b=nullptr;};
struct Data {
    fs::path dir;int group=-1,groups=0,seq=0;bool on=false;
    std::vector<Map> maps;
    json slots=json::array(),copies=json::array(),graphs=json::array(),syncs=json::array(),captures=json::object(),faults=json::array();
    json nodes=json::array();std::map<const ggml_tensor*,int> ids;
    std::map<const void*,int> buffers;
    std::array<std::vector<int32_t>,8> routes;
    std::array<unsigned,8> downloads{};
    std::map<std::pair<int,int>,std::array<uint16_t,384>> layer_counts;
    Pending pending;ggml_backend_sched_eval_callback prior=nullptr;void *opaque=nullptr;ggml_backend_sched_t sched=nullptr;
};
Data &data(){static Data *v=new Data;return *v;}
bool target(const std::string &s,const std::string &name) {
    auto i=s.find(name);return i!=std::string::npos && (i+name.size()==s.size()||!std::isdigit(static_cast<unsigned char>(s[i+name.size()])));
}
bool ffn(const std::string &n) {return (n.find("ffn_")!=std::string::npos && target(n,"-7")) || n.find("blk.7.ffn_")!=std::string::npos;}
bool weights(const std::string &n){return n.find("blk.7.ffn_")!=std::string::npos && n.find("_exps.weight")!=std::string::npos;}
void fault(const std::string &s){if(data().faults.size()<25)data().faults.push_back(s);}
void save(const fs::path &p,const json &v){auto tmp=p.string()+".tmp";std::ofstream f(tmp);f<<v.dump()<<'\n';f.close();if(!f)std::abort();fs::rename(tmp,p);}
void read_maps() {
    std::ifstream s("/proc/self/maps");std::string line;while(std::getline(s,line)){
        auto at=line.find("/");if(at==std::string::npos||line.find(".gguf",at)==std::string::npos)continue;
        unsigned long a,b,o;if(std::sscanf(line.c_str(),"%lx-%lx %*s %lx",&a,&b,&o)==3)
            data().maps.push_back({a,b,o,fs::path(line.substr(at)).filename()});
    }
}
int buffer_no(ggml_backend_buffer_t b){auto &m=data().buffers;auto i=m.find(b);if(i!=m.end())return i->second;int id=m.size()+1;m[b]=id;return id;}
json desc(const ggml_tensor *t) {
    if(!t)return nullptr;
    auto *root=t;while(!root->buffer && root->view_src)root=root->view_src;
    json v={{"name",t->name},{"op",ggml_op_name(t->op)},{"type",ggml_type_name(t->type)},{"type_id",int(t->type)},
       {"ne",{t->ne[0],t->ne[1],t->ne[2],t->ne[3]}},{"nb",{t->nb[0],t->nb[1],t->nb[2],t->nb[3]}},
       {"bytes",ggml_nbytes(t)},{"flags",t->flags},{"offset",t->view_offs}};
    if(root->buffer){
        void *base=ggml_backend_buffer_get_base(root->buffer);v["buffer_owner"]=ggml_backend_buffer_name(root->buffer);
        v["buffer_id"]=buffer_no(root->buffer);v["buffer_usage"]=int(ggml_backend_buffer_get_usage(root->buffer));
        if(t->data && base)v["buffer_offset"]=uintptr_t(t->data)-uintptr_t(base);
    }
    return v;
}
void graph_dag(const ggml_tensor *t) {
    auto &d=data();if(!t || d.ids.count(t) || d.ids.size()>210)return;
    int id=d.ids.size();d.ids[t]=id;
    bool boundary=std::string(t->name)=="ffn_norm-7" || target(t->name,"ffn_moe_topk-7") || target(t->name,"ffn_moe_weights_scaled-7") || target(t->name,"ffn_moe_weights_norm-7");
    json edge=json::array();
    if(!boundary)for(auto *s:t->src){if(!s)break;graph_dag(s);edge.push_back(d.ids.count(s)?d.ids.at(s):-1);}
    auto v=desc(t);v["id"]=id;v["src"]=edge;
    v["op_params"]=std::vector<int32_t>(t->op_params,t->op_params+GGML_MAX_OP_PARAMS/4);
    d.nodes.push_back(v);
}
bool callback(ggml_tensor *t,bool ask,void*) {
    static const std::vector<std::string> wanted={"ffn_norm-7","ffn_moe_weights-7","ffn_moe_weights_norm-7","ffn_moe_weights_scaled-7",
      "ffn_moe_out-7","ffn_swiglu_limited-7","ffn_swiglu-7","ffn_silu-7","ffn_out-7"};
    const std::string name(t->name);
    bool want=std::find(wanted.begin(),wanted.end(),name)!=wanted.end();
    if(ask)return want;
    if(!want || data().group!=1)return true;
    size_t size=ggml_nbytes(t);if(size>16*1024*1024||!t->data){fault("capture size "+name);return true;}
    std::vector<unsigned char> copy(size);ggml_backend_tensor_get(t,copy.data(),0,size);
    std::ofstream f(data().dir/(name+".bin"),std::ios::binary);f.write((char*)copy.data(),size);f.close();
    if(!f)fault("write "+name);
    data().captures[name]=desc(t);return true;
}
int routing_layer(const char *name) {
    const char *p=std::strstr(name,"ffn_moe_topk-");
    if(!p) return -1;
    p+=std::strlen("ffn_moe_topk-");
    if(!std::isdigit(static_cast<unsigned char>(*p))) return -1;
    char *end=nullptr;
    long id=std::strtol(p,&end,10);
    return id>=0 && id<40 ? static_cast<int>(id) : -1;
}
void count_existing_read(const Pending &p) {
    const auto *t=p.t;
    const int layer=routing_layer(t->name);
    if(layer<0 || t->type!=GGML_TYPE_I32 || t->ne[0]!=6 || t->ne[1]!=128) return;
    std::array<uint16_t,384> counts{};
    for(int token=0;token<128;++token) for(int slot=0;slot<6;++slot) {
        const size_t at=token*t->nb[1]+slot*t->nb[0];
        if(at+4>p.bytes) return;
        int32_t id;
        std::memcpy(&id,static_cast<const char*>(p.host)+at,sizeof(id));
        if(id<0 || id>=384) return;
        ++counts[id];
    }
    auto &s=data();
    auto result=s.layer_counts.emplace(std::make_pair(layer,s.group),counts);
    if(!result.second && result.first->second!=counts) fault("different host route reads in one layer/group");
}
void record_ids(const ggml_tensor *t,const void *src,size_t len,const char *method) {
    auto &d=data();if(d.group<0||d.group>=8||t->type!=GGML_TYPE_I32||t->ne[0]!=6||t->ne[1]!=128)return;
    auto &ids=d.routes[d.group];std::vector<int32_t> ordered;
    for(int j=0;j<128;j++)for(int i=0;i<6;i++){
        size_t off=i*t->nb[0]+j*t->nb[1];int32_t val;
        if(off+4>len){fault("short route");return;}
        std::memcpy(&val,(const char*)src+off,4);if(val<0||val>=384){fault("invalid expert id");return;}ordered.push_back(val);
    }
    if(!ids.empty() && ids!=ordered)fault("conflicting route");
    if(ids.empty()) {ids=std::move(ordered);d.slots.push_back({{"group",d.group},{"method",method},{"tensor",desc(t)}});}
}
}
extern "C" void ggml_backend_sched_set_eval_callback(ggml_backend_sched_t s,ggml_backend_sched_eval_callback cb,void *p) {
 static auto real=next<decltype(&ggml_backend_sched_set_eval_callback)>("ggml_backend_sched_set_eval_callback");
 data().prior=cb;data().opaque=p;real(s,cb,p);
}
extern "C" enum ggml_status ggml_backend_sched_graph_compute_async(ggml_backend_sched_t s,ggml_cgraph *g) {
 static auto real=next<decltype(&ggml_backend_sched_graph_compute_async)>("ggml_backend_sched_graph_compute_async");
 static auto setcb=next<decltype(&ggml_backend_sched_set_eval_callback)>("ggml_backend_sched_set_eval_callback");
 auto &d=data();if(!d.on)return real(s,g);
 d.group=d.groups++;d.sched=s;
 if(d.group==1){for(int i=0;i<ggml_graph_n_nodes(g);i++){auto *t=ggml_graph_node(g,i);if(std::string(t->name)=="ffn_out-7"){graph_dag(t);break;}}
     if(d.prior)fault("prior eval hook");else setcb(s,callback,nullptr);}
 auto rc=real(s,g);
 if(d.group==1 && !d.prior)setcb(s,nullptr,nullptr);
 d.group=-1;d.sched=nullptr;return rc;
}
extern "C" void ggml_backend_tensor_get_async(ggml_backend_t b,const ggml_tensor *t,void *dst,size_t offset,size_t size){
 static auto real=next<decltype(&ggml_backend_tensor_get_async)>("ggml_backend_tensor_get_async");
 auto &d=data();if(d.on&&d.group>=0&&d.group<8 && offset==0&&routing_layer(t->name)>=0){
   d.pending={t,dst,size,b};if(routing_layer(t->name)==7)++d.downloads[d.group];}
 real(b,t,dst,offset,size);
}
extern "C" void ggml_backend_synchronize(ggml_backend_t b){
 static auto real=next<decltype(&ggml_backend_synchronize)>("ggml_backend_synchronize");real(b);
 auto &d=data();if(d.on&&d.group>=0){
    ++d.seq;if(d.pending.t&&d.pending.b==b){count_existing_read(d.pending);if(routing_layer(d.pending.t->name)==7)record_ids(d.pending.t,d.pending.host,d.pending.bytes,"existing DtoH after its sync");d.pending={};}
 }
}
extern "C" void ggml_backend_tensor_set_async(ggml_backend_t b,ggml_tensor *t,const void *src,size_t off,size_t size){
 static auto real=next<decltype(&ggml_backend_tensor_set_async)>("ggml_backend_tensor_set_async");
 auto &d=data();if(d.on&&d.group>=0&&weights(t->name)){
    auto v=json{{"group",d.group},{"order",++d.seq},{"name",t->name},{"backend",ggml_backend_name(b)},{"offset",off},{"bytes",size},{"stride",t->nb[2]}};
    for(const auto &m:d.maps)if(uintptr_t(src)>=m.lo&&uintptr_t(src)+size<=m.hi){
        v["source_file"]=m.file;v["source_offset"]=m.off+uintptr_t(src)-m.lo;break;}
    if(d.group==1){auto ds=desc(t);v["destination_buffer"]=ds.value("buffer_id",0);v["destination_base"]=ds.value("buffer_offset",uint64_t(0));}
    d.copies.push_back(std::move(v));
 }
 real(b,t,src,off,size);
}
extern "C" enum ggml_status ggml_backend_graph_compute_async(ggml_backend_t b,ggml_cgraph *g){
 static auto real=next<decltype(&ggml_backend_graph_compute_async)>("ggml_backend_graph_compute_async");
 auto &d=data();if(!d.on || d.group<0 || d.group>=8)return real(b,g);
 json selected=json::array();
 for(int i=0;i<ggml_graph_n_nodes(g);i++){
     const auto *t=ggml_graph_node(g,i);
     if(t->op==GGML_OP_MUL_MAT_ID && weights(t->src[0]->name) && d.routes[d.group].empty()){
         const auto *r=t->src[2];size_t bytes=ggml_nbytes(r);if(bytes<1024*1024){
         fault("layer 7 existing route read unavailable");}
     }
     if(d.group!=1)continue;
     bool related=ffn(t->name);
     for(auto *src:t->src){if(!src)break;related|=ffn(src->name);}
     if(related){json v=desc(t);v["index"]=i;v["src"]=json::array();for(auto *src:t->src){if(!src)break;v["src"].push_back(desc(src));}selected.push_back(std::move(v));}
 }
 if(!selected.empty())d.graphs.push_back({{"order",++d.seq},{"backend",ggml_backend_name(b)},{"nodes_total",ggml_graph_n_nodes(g)},{"nodes",selected}});
 return real(b,g);
}
extern "C" int32_t llama_process(llama_context *ctx,llama_process_type type,llama_batch_ext *batch){
 static auto real=next<decltype(&llama_process)>("llama_process");
 auto &d=data();const char *dir=std::getenv("X9_LAYER_DIR");
 if(!dir||!batch||type!=LLAMA_PROCESS_TYPE_DECODE||!fs::exists(fs::path(dir)/"arm")||d.groups)return real(ctx,type,batch);
 if(batch->tokens.size()!=1024)return -1;
 for(int i=0;i<1024;i++)if(batch->tokens[i].pos[0]!=98304+i)return -1;
 d.dir=dir;read_maps();d.on=true;auto begin=stamp();int rc=real(ctx,type,batch);auto end=stamp();d.on=false;
 json counts=json::array();
 for(const auto &kv:d.layer_counts) counts.push_back({{"layer",kv.first.first},{"group",kv.first.second},{"counts",kv.second}});
 save(d.dir/"host-route-counts.json",counts);
 std::vector<int32_t> actual_ids,positions;
 for(const auto &token:batch->tokens){actual_ids.push_back(token.id);positions.push_back(token.pos[0]);}
 save(d.dir/"physical-batch.json",{{"ids",actual_ids},{"positions",positions},{"observed_group",1}});
 save(d.dir/"routes.json",{{"ordered",d.routes},{"downloads",d.downloads},{"source",d.slots}});
 save(d.dir/"ranges.json",d.copies);save(d.dir/"graphs.json",d.graphs);save(d.dir/"dag.json",d.nodes);
 save(d.dir/"receipt.json",{{"layer",7},{"groups",d.groups},{"rc",rc},{"capture_only",true},{"activation_group",1},{"begin_ns",begin},{"end_ns",end},{"tensors",d.captures},{"faults",d.faults}});
 return rc;
}
