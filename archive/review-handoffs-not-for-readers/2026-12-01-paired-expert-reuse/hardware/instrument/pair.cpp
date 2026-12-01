// Shared resident weights and one reused projection stage. All copy and inference work uses
// the same unmodified ggml CUDA backend stream; only upload range and submission order vary.
#include "graphs.hpp"
#include <random>
#include <sys/syscall.h>
#include <sstream>

using Groups = std::array<Group*,2>;
using Mask = std::array<bool,384>;
using Ranges = std::array<std::vector<Range>,3>;
static const std::array<std::string,3> projection_names={"gate","up","down"};

static json memory_point(){
    size_t free=0,total=0;ck(cudaMemGetInfo(&free,&total));
    std::ifstream input("/proc/self/status");json host=json::object();std::string line;
    while(std::getline(input,line)){
        std::istringstream parts(line);std::string key;size_t kib;
        if(parts>>key>>kib) {
            if(key=="VmRSS:"||key=="VmHWM:"||key=="VmLck:"||key=="VmPin:"||key=="RssAnon:"||key=="RssFile:")
                host[key.substr(0,key.size()-1)]=kib*1024;
        }
    }
    return {{"mono_ns",ns()},{"cuda_free",free},{"cuda_total",total},{"cuda_used",total-free},{"host",host}};
}
struct Projection {
    Tensor *tensor=nullptr;
    const char *source=nullptr;
    size_t width=0,base_offset=0;
};
struct Resident {
    Weights host;
    ggml_backend_t gpu;
    ggml_context *stage_meta,*shared_meta;
    ggml_backend_buffer_t stage,shared;
    std::map<std::string,Tensor*> weights;
    std::array<Projection,3> proj;
    static ggml_context *ctx(){auto *p=ggml_init({8*1024*1024,nullptr,true});need(p,"weight metadata");return p;}
    static std::string name(const std::string &s){return "blk.7.ffn_"+s+".weight";}
    explicit Resident(const json &model,const fs::path &model_dir,const json &dag):
            host(model,model_dir),gpu(ggml_backend_cuda_init(0)),stage_meta(ctx()),shared_meta(ctx()){
        need(gpu,"CUDA backend");
        std::map<std::string,size_t> off;size_t low=SIZE_MAX,allocation=0;
        for(const auto &node:dag){
            const std::string label=node["name"];
            if(label.find("_exps.weight#")==std::string::npos)continue;
            for(const auto &p:projection_names){
                const auto key=p+"_exps";
                if(label.find(name(key))!=std::string::npos){
                    off[key]=node.at("buffer_offset");low=std::min(low,off[key]);
                }
            }
        }
        need(off.size()==3 && off["gate_exps"]==off["up_exps"],"physical gate/up overlap");
        auto buft=ggml_backend_get_default_buffer_type(gpu);
        for(const auto &[full,v]:model.items()){
            auto begin=full.find("ffn_")+4;
            const std::string key=full.substr(begin,full.size()-begin-7);
            bool is_shared=key.find("shexp")!=std::string::npos;
            auto dims=v.at("ne").get<std::vector<int64_t>>();
            auto *tensor=ggml_new_tensor(is_shared?shared_meta:stage_meta,ggml_type(v.at("type").get<int>()),4,dims.data());
            need(tensor && ggml_nbytes(tensor)==v.at("bytes").get<size_t>(),"GGUF shape");
            ggml_set_name(tensor,full.c_str());weights[key]=tensor;
            if(!is_shared)allocation=std::max(allocation,off.at(key)-low+ggml_backend_buft_get_alloc_size(buft,tensor));
        }
        stage=ggml_backend_alloc_buffer(gpu,allocation);need(stage,"one physical stage");
        ggml_backend_buffer_set_usage(stage,GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        ggml_backend_buffer_clear(stage,0);
        for(size_t i=0;i<3;i++){
            std::string key=projection_names[i]+"_exps";
            auto *t=weights.at(key);size_t delta=off.at(key)-low;
            need(ggml_backend_tensor_alloc(stage,t,static_cast<char*>(ggml_backend_buffer_get_base(stage))+delta)==GGML_STATUS_SUCCESS,"alias staged weights");
            proj[i]={t,host.host.at(name(key)),t->nb[2],delta};
        }
        shared=ggml_backend_alloc_ctx_tensors(shared_meta,gpu);need(shared,"resident shared weights");
        ggml_backend_buffer_set_usage(shared,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for(const auto &p:projection_names){
            const auto key=p+"_shexp";auto *t=weights.at(key);
            const char *start=host.host.at(name(key));
            // These permanent tensors adjoin pin-registration boundaries in the GGUF shard.
            std::vector<char> staging(start,start+ggml_nbytes(t));
            ggml_backend_tensor_set(t,staging.data(),0,staging.size());
        }
        ggml_backend_synchronize(gpu);
    }
    json layout() const{
        json offsets=json::object();size_t pinned=0;
        for(size_t i=0;i<3;i++)offsets[projection_names[i]]={{"stage_offset",proj[i].base_offset},{"tensor_bytes",ggml_nbytes(proj[i].tensor)},{"expert_width",proj[i].width}};
        for(auto interval:host.registered)pinned+=interval.second-interval.first;
        return {{"physical_stage",ggml_backend_buffer_get_size(stage)},{"shared_weights",ggml_backend_buffer_get_size(shared)},
                {"host_registered",pinned},{"offsets",offsets}};
    }
    ~Resident(){ggml_backend_synchronize(gpu);ggml_backend_buffer_free(shared);ggml_backend_buffer_free(stage);
        ggml_free(shared_meta);ggml_free(stage_meta);ggml_backend_free(gpu);}
};
static void include(Mask &m,const std::vector<int32_t> &route){
    for(auto id:route)m[static_cast<size_t>(id)]=true; // validated at fixture load
}
static Ranges build_ranges(const Mask &used,const Resident &resident){
    Ranges out;
    for(size_t at=0;at<used.size();){
        if(!used[at]){++at;continue;}
        size_t end=at+1;while(end<used.size() && used[end])++end;
        for(size_t i=0;i<3;i++){
            const size_t w=resident.proj[i].width;
            const size_t pad=end<used.size()?std::min<size_t>(512,w):0;
            out[i].push_back({at*w,(end-at)*w+pad});
        }
        at=end;
    }
    return out;
}
enum class Mode {serial,union_once,projection_repeat};
static std::string label(Mode m){return m==Mode::serial?"serial":m==Mode::union_once?"union":"projection_repeat";}
struct Segment {bool copy;int projection;int group;uint64_t begin,end,bytes;size_t count;};
struct Runner {
    Resident &r;Event anchor,first,last;
    explicit Runner(Resident &weights):r(weights),anchor(r.gpu),first(r.gpu),last(r.gpu){}
    json trial(Mode mode,const Groups &groups,bool detail){
        const long tid=syscall(SYS_gettid);
        std::array<Segment,16> operations{};size_t logs=0;
        std::array<Ranges,2> indiv;Ranges united;
        const uint64_t begin=ns();
        anchor.record(r.gpu);
        ck(cudaEventSynchronize(anchor.e));
        const uint64_t anchor_done=ns();
        const uint64_t plan_start=ns();
        if(mode==Mode::union_once){
            Mask mask{};include(mask,groups[0]->route);include(mask,groups[1]->route);united=build_ranges(mask,r);
        }else{
            for(int g=0;g<2;g++){Mask mask{};include(mask,groups[g]->route);indiv[g]=build_ranges(mask,r);}
        }
        const uint64_t plan_end=ns();
        uint64_t sent=0;size_t copies=0;
        auto upload=[&](int i,int g){
            const auto &v=(g<0?united:indiv[g])[i];auto &p=r.proj[i];const auto t=ns();uint64_t sum=0;
            for(const auto &range:v){
                ggml_backend_tensor_set_async(r.gpu,p.tensor,p.source+range.offset,range.offset,range.len);
                sum+=range.len;
            }
            operations[logs++]={true,i,g,t,ns(),sum,v.size()};sent+=sum;copies+=v.size();
        };
        auto compute=[&](int i,int g){
            const auto t=ns();groups[g]->projection(i);
            operations[logs++]={false,i,g,t,ns(),0,0};
            if(i==2)(g==0?first:last).record(r.gpu);
        };
        if(mode==Mode::serial){
            for(int g=0;g<2;g++)for(int i=0;i<3;i++){upload(i,g);compute(i,g);}
        }else{
            for(int i=0;i<3;i++){
                if(mode==Mode::union_once)upload(i,-1);
                for(int g=0;g<2;g++){
                    if(mode==Mode::projection_repeat)upload(i,g);
                    compute(i,g);
                }
            }
        }
        ck(cudaEventSynchronize(last.e));const auto end=ns();
        json result={{"mode",label(mode)},{"start_ns",begin},{"end_ns",end},{"wall_ms",double(end-begin)/1e6},
          {"anchor_ack_ns",anchor_done},{"range_build_ns",plan_end-plan_start},{"range_build_begin",plan_start},{"range_build_end",plan_end},
          {"group0_device_ms",elapsed(anchor,first)},{"group1_device_ms",elapsed(anchor,last)},
          {"routed_bytes",sent},{"routed_copies",copies},{"linux_main_tid",tid}};
        if(detail){
            result["ops"]=json::array();
            for(size_t n=0;n<logs;n++){
                const auto &op=operations[n];
                json v={{"kind",op.copy?"copy":"compute"},{"projection",projection_names[op.projection]},
                    {"group",op.group},{"begin",op.begin},{"end",op.end},{"bytes",op.bytes},{"count",op.count}};
                if(op.copy){
                    const auto &spans=(op.group<0?united:indiv[op.group])[op.projection];
                    for(const auto &a:spans)v["ranges"].push_back({a.offset,a.len});
                }
                result["ops"].push_back(std::move(v));
            }
        }
        return result;
    }
    void one(Group &g){
        Mask used{};include(used,g.route);auto rs=build_ranges(used,r);
        for(int i=0;i<3;i++){
            auto &p=r.proj[i];
            for(const auto &a:rs[i])ggml_backend_tensor_set_async(r.gpu,p.tensor,p.source+a.offset,a.offset,a.len);
            g.projection(i);
        }
        ggml_backend_synchronize(r.gpu);
    }
};
struct Block {std::string family; Mode a,b; bool reversed;int id;};
static void provider_receipt(const fs::path &out){
    json v=json::object();
    for(const char *s:{"ggml_backend_cuda_init","ggml_backend_graph_compute_async","ggml_mul_mat_id","cudaMemcpyAsync","cublasGemmEx"}){
        Dl_info i{};void *fn=dlsym(RTLD_DEFAULT,s);need(fn&&dladdr(fn,&i),"provider");v[s]=fs::canonical(i.dli_fname);
    }
    save(out/"providers.json",v);
}
static void trace_arm(const fs::path &dir){
    wait_trace(dir/"loaded.json");std::ofstream(dir/"start").close();wait_trace(dir/"armed.json");
}
static void trace_finish(const fs::path &dir){
    std::ofstream(dir/"stop").close();wait_trace(dir/"complete.json");
}
int main(int argc,char **argv)try{
    need(argc==5,"pair evidence output model-directory timed|trace|memory");
    const fs::path ev=argv[1],out=argv[2];const std::string run_mode=argv[4];
    const bool trace=run_mode=="trace",memtrace=run_mode=="memory";
    need(trace||memtrace||run_mode=="timed","unknown mode");provider_receipt(out);
    const auto spec=load(ev/"model-layer.json"),dag=load(ev/"group0/dag.json");
    const auto routes=load(ev/"group1/routes.json")["ordered"].get<std::vector<std::vector<int32_t>>>();
    const auto guard=load(ev/"fixture-plan.json");
    const auto want_union=guard["union_bytes"].get<uint64_t>();
    const auto want_separate=guard["separate_bytes"][0].get<uint64_t>()+guard["separate_bytes"][1].get<uint64_t>();
    const char *capture=std::getenv("X9_TRACE_DIR");fs::path dir=capture?capture:"";
    ck(cudaSetDevice(0));ck(cudaFree(nullptr));
    if(memtrace)trace_arm(dir);
    json mem=json::object(),warm=json::array(),quality=json::object(),times=json::array();
    auto sample=[&](const char *n){mem["checkpoints"][n]=memory_point();};
    sample("before_weights");
    {
        Resident resident(spec,argv[3],dag);mem["layout"]=resident.layout();sample("shared_and_stage");
        Runner runner(resident);
        Group a(resident.gpu,resident.weights,ev/"group0",routes[0]);sample("one_group_allocated");
        for(int i=0;i<2;i++)runner.one(a);
        need(a.result(a.joined)==a.reference,"single-group baseline mismatch");sample("one_group_warm");
        Group b(resident.gpu,resident.weights,ev/"group1",routes[1]);sample("two_groups_allocated");Groups groups={&a,&b};
        mem["group_activation_bytes"]={ggml_backend_buffer_get_size(a.activations),ggml_backend_buffer_get_size(b.activations)};
        auto pa=(uintptr_t)ggml_backend_buffer_get_base(a.activations),pb=(uintptr_t)ggml_backend_buffer_get_base(b.activations);
        need(pa+ggml_backend_buffer_get_size(a.activations)<=pb || pb+ggml_backend_buffer_get_size(b.activations)<=pa,"activation arenas overlap");
        mem["independent_activation_arenas"]=true;
        for(Mode m:{Mode::serial,Mode::union_once,Mode::projection_repeat}){
            warm.push_back(runner.trial(m,groups,true));
            bool correct=true;
            for(int i=0;i<2;i++){
                auto &g=*groups[i];auto y=g.result(g.joined),r=g.result(g.routed),s=g.result(g.shared_act);auto tag=label(m)+"-g"+std::to_string(i);
                quality[tag]={{"joined",diff(y,g.reference)},{"routed",diff(r,g.reference_routed)},{"shared",diff(s,g.reference_shared)}};
                binary(out/(tag+"-joined.f32"),y);
                if(m==Mode::serial||m==Mode::union_once){
                    binary(out/(tag+"-routed.f32"),r);binary(out/(tag+"-shared.f32"),s);
                }
                correct &= (y==g.reference && r==g.reference_routed && s==g.reference_shared);
            }
            save(out/"quality.json",quality);need(correct,"actual model FFN mismatch in "+label(m));
        }
        for(int i=0;i<2;i++)for(Mode m:{Mode::serial,Mode::union_once,Mode::projection_repeat})runner.trial(m,groups,false);
        sample("two_groups_warm");save(out/"warmup.json",warm);save(out/"memory.json",mem);
        auto go=[&](Mode m,const std::string &family,int block,int rep,int idx,bool rev){
            auto v=runner.trial(m,groups,trace);
            need(v.at("routed_bytes").get<uint64_t>()==(m==Mode::union_once?want_union:want_separate),"submitted transfer volume");
            v["family"]=family;v["block"]=block;v["rep"]=rep;v["index"]=idx;v["reverse"]=rev;
            bool ea=a.result(a.joined)==a.reference,eb=b.result(b.joined)==b.reference;
            v["joined_matches_live"]={ea,eb};need(ea&&eb,"timed pair output changed");
            times.push_back(v);
        };
        if(trace)trace_arm(dir);
        if(run_mode=="timed"){
            std::vector<Block> todo;
            for(int i=0;i<12;i++)todo.push_back({"primary",Mode::serial,Mode::union_once,bool(i%2),i});
            for(int i=0;i<8;i++)todo.push_back({"same_order",Mode::projection_repeat,Mode::union_once,bool(i%2),i});
            for(int i=0;i<4;i++)todo.push_back({"repeat",Mode::serial,Mode::serial,bool(i%2),i});
            std::mt19937 gen(7812067);std::shuffle(todo.begin(),todo.end(),gen);
            for(size_t k=0;k<todo.size();k++){auto block=todo[k];auto x=block.reversed?block.b:block.a,y=block.reversed?block.a:block.b;
                std::array<Mode,4> seq={x,y,y,x};for(int i=0;i<4;i++)go(seq[i],block.family,int(k),block.id,i,block.reversed);}
        }else{
            for(auto m:{Mode::serial,Mode::union_once,Mode::projection_repeat}){
                if(memtrace)sample(("before_"+label(m)).c_str());
                go(m,run_mode,0,0,int(times.size()),false);
                if(memtrace)sample(("after_"+label(m)).c_str());
            }
        }
        if(trace)trace_finish(dir);
        sample("end_of_trials");save(out/"measurements.json",times);
    }
    sample("after_teardown");if(memtrace)trace_finish(dir);save(out/"memory.json",mem);
    return 0;
}catch(const std::exception &e){std::fprintf(stderr,"pair runner: %s\n",e.what());return 1;}
