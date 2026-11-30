#include "local_support.hpp"
#include "ggml-impl.h"
#include <sys/syscall.h>
using Tensor=ggml_tensor;
struct Graph {
    std::vector<Tensor*> nodes;ggml_cgraph view{};
    void setup(ggml_cgraph *full,std::vector<Tensor*> ops) {
        nodes=std::move(ops);view=*full;
        view.nodes=nodes.data();view.n_nodes=int(nodes.size());view.n_leafs=0;view.size=0;view.leafs=nullptr;
        view.grad_accs=nullptr;view.grads=nullptr;view.uid=0;
    }
    void run(ggml_backend_t gpu) {need(ggml_backend_graph_compute_async(gpu,&view)==GGML_STATUS_SUCCESS,"GPU graph compute");}
};
struct Layer {
    fs::path fixtures,out;json model,plan,dag,mem;
    Weights host;
    ggml_backend_t gpu;ggml_context *context,*weight_meta,*shared_meta;
    ggml_backend_buffer_t stage,shared,activations;
    std::map<std::string,Tensor*> wt;
    std::map<std::string,std::vector<Range>> ranges;
    Tensor *x,*x3,*ids,*slots,*scale,*routed,*shared_act,*joined;
    Graph gate,up,down,shared_early,finish;
    uint64_t shared_submit_begin=0,shared_submit_end=0,gate_copy_submit_begin=0,gate_copy_submit_end=0;
    long copy_tid=0;
    cudaStream_t dma;Event released,uploaded,copy_start,shared_start,shared_end;
    CopyThread copier;uint64_t transfer_bytes=0;
    struct Snapshot{size_t free,total;};
    Snapshot read_mem(){Snapshot s{};ck(cudaMemGetInfo(&s.free,&s.total));return s;}
    void log_mem(const char *key){auto m=read_mem();mem[key]={{"free",m.free},{"total",m.total}};}
    static ggml_context* ctx(){auto *p=ggml_init({8*1024*1024,nullptr,true});need(p,"ggml metadata");return p;}
    static std::string key(const std::string &s){return "blk.7.ffn_"+s+".weight";}
    Tensor *weight(const std::string &shortname){return wt.at(shortname);}
    Tensor *name(Tensor *t,const char *n){
        ggml_set_name(t,n);
        for(const auto &v:dag)if(v.at("name")==n) {
            auto params=v.at("op_params").get<std::vector<int32_t>>();
            need(params.size()*sizeof(int32_t)==sizeof(t->op_params),"op params");
            std::memcpy(t->op_params,params.data(),sizeof(t->op_params));break;
        }
        return t;
    }
    explicit Layer(const fs::path &ev,const fs::path &directory,const fs::path &models):
        fixtures(ev/"layer"),out(directory),model(load(ev/"model-layer.json")),plan(load(ev/"layer-plan.json")),
        dag(load(fixtures/"dag.json")),host(model,models),gpu(ggml_backend_cuda_init(0)),
        released(gpu),uploaded(gpu),copy_start(gpu),shared_start(gpu),shared_end(gpu) {
        need(gpu,"CUDA backend");log_mem("after_backend_init");context=ctx();weight_meta=ctx();shared_meta=ctx();
        ck(cudaStreamCreateWithFlags(&dma,cudaStreamNonBlocking));
        std::map<std::string,size_t> offsets;size_t low=SIZE_MAX,sz=0;
        auto buft=ggml_backend_get_default_buffer_type(gpu);
        for(const auto &v:dag){std::string n=v["name"];if(n.find("_exps.weight#")!=n.npos){
            for(const std::string q:{"gate","up","down"})if(n.find(key(q+"_exps"))!=n.npos){
                offsets[q+"_exps"]=v["buffer_offset"];low=std::min(low,offsets[q+"_exps"]);}}}
        for(auto &[k,v]:model.items()){
            const auto i=k.find("ffn_")+4;std::string shortname=k.substr(i,k.size()-i-7);
            bool is_shared=shortname.find("shexp")!=shortname.npos;auto ne=v["ne"].get<std::vector<int64_t>>();
            auto *t=ggml_new_tensor(is_shared?shared_meta:weight_meta,ggml_type(v["type"].get<int>()),4,ne.data());
            wt[shortname]=t;ggml_set_name(t,k.c_str());need(ggml_nbytes(t)==v["bytes"].get<size_t>(),"weight size");
            if(!is_shared)sz=std::max(sz,offsets.at(shortname)-low+ggml_backend_buft_get_alloc_size(buft,t));
        }
        stage=ggml_backend_alloc_buffer(gpu,sz);need(stage,"reused staging allocation");
        ggml_backend_buffer_set_usage(stage,GGML_BACKEND_BUFFER_USAGE_COMPUTE);ggml_backend_buffer_clear(stage,0);
        for(auto &[k,off]:offsets)need(ggml_backend_tensor_alloc(stage,wt.at(k),(char*)ggml_backend_buffer_get_base(stage)+(off-low))==GGML_STATUS_SUCCESS,"stage tensor");
        shared=ggml_backend_alloc_ctx_tensors(shared_meta,gpu);need(shared,"resident shared weights");
        ggml_backend_buffer_set_usage(shared,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        // Shared GGUF tensors adjoin page-aligned registrations for routed tensors. Upload
        // each permanent shared weight from a uniformly pageable allocation before timing.
        for(const auto &s:{"gate_shexp","up_shexp","down_shexp"}){
            const size_t n=ggml_nbytes(weight(s));const char *original=host.host.at(key(s));
            std::vector<char> setup_copy(original,original+n);
            need(weight(s)->data!=nullptr,"shared destination");
            ggml_backend_tensor_set(weight(s),setup_copy.data(),0,n);
        }
        for(auto &v:plan["groups"][0]["projections"]){
            std::string n=v["tensor"];auto q=n.substr(n.find("ffn_")+4,n.size()-(n.find("ffn_")+4)-7);
            for(auto &r:v["ranges"]){size_t off=r[0],len=r[1];need(off+len<=ggml_nbytes(weight(q)),"checked padding range");ranges[q].push_back({off,len});transfer_bytes+=len;}
        }
        need(transfer_bytes==plan["group0_copy_bytes"].get<uint64_t>(),"total payload");
        x=ggml_new_tensor_2d(context,GGML_TYPE_F32,5120,128);ggml_set_name(x,"ffn_norm-7");
        x3=ggml_reshape_3d(context,x,5120,1,128);
        slots=ggml_new_tensor_2d(context,GGML_TYPE_I32,384,128);
        ids=ggml_view_2d(context,slots,6,128,384*4,0);ggml_set_name(ids,"ffn_moe_topk-7");
        scale=ggml_new_tensor_3d(context,GGML_TYPE_F32,1,6,128);ggml_set_name(scale,"ffn_moe_weights_scaled-7");
        auto *rg=name(ggml_mul_mat_id(context,weight("gate_exps"),x3,ids),"ffn_moe_gate-7");
        auto *ru=name(ggml_mul_mat_id(context,weight("up_exps"),x3,ids),"ffn_moe_up-7");
        auto *ra=name(ggml_swiglu_clamp(context,rg,ru,10.0f),"ffn_moe_swiglu_limited-7");
        auto *rd=name(ggml_mul_mat_id(context,weight("down_exps"),ra,ids),"ffn_moe_down-7");
        auto *rw=name(ggml_mul(context,rd,scale),"ffn_moe_weighted-7");
        std::vector<Tensor*> down_ops={rd,rw},views;
        for(int i=0;i<6;i++){auto *v=ggml_view_2d(context,rw,5120,128,rw->nb[2],i*rw->nb[1]);views.push_back(v);down_ops.push_back(v);}
        routed=views[0];for(int i=1;i<6;i++){routed=ggml_add(context,routed,views[i]);down_ops.push_back(routed);}
        name(routed,"ffn_moe_out-7");
        auto *sg=name(ggml_mul_mat(context,weight("gate_shexp"),x),"ffn_gate-7");
        auto *su=name(ggml_mul_mat(context,weight("up_shexp"),x),"ffn_up-7");
        shared_act=name(ggml_swiglu_clamp(context,sg,su,10.0f),"ffn_swiglu_limited-7");
        auto *sd=name(ggml_mul_mat(context,weight("down_shexp"),shared_act),"ffn_shexp-7");
        joined=name(ggml_add(context,routed,sd),"ffn_out-7");
        auto *all=ggml_new_graph_custom(context,128,false);
        for(auto *v:views)ggml_build_forward_expand(all,v);
        ggml_build_forward_expand(all,joined);
        gate.setup(all,{rg});up.setup(all,{ru,ra});down.setup(all,down_ops);
        shared_early.setup(all,{sg,su,shared_act});finish.setup(all,{sd,joined});
        activations=ggml_backend_alloc_ctx_tensors(context,gpu);need(activations,"FFN activations");
        ggml_backend_buffer_set_usage(activations,GGML_BACKEND_BUFFER_USAGE_COMPUTE);ggml_backend_buffer_clear(activations,0);
        auto set=[&](Tensor *t,const std::string &file){auto v=bytes(fixtures/file);need(v.size()==ggml_nbytes(t),"fixture size "+file);ggml_backend_tensor_set(t,v.data(),0,v.size());};
        set(x,"ffn_norm-7.bin");set(scale,"ffn_moe_weights_scaled-7.bin");
        auto ordered=load(fixtures/"routes.json")["ordered"][0].get<std::vector<int32_t>>();
        std::vector<int32_t> backing(384*128,0);for(int t=0;t<128;t++)std::copy_n(ordered.data()+t*6,6,backing.data()+t*384);
        ggml_backend_tensor_set(slots,backing.data(),0,backing.size()*4);
        ggml_backend_synchronize(gpu);released.record(gpu);ck(cudaEventSynchronize(released.e));
        mem["buffers"]={{"expert_staging",ggml_backend_buffer_get_size(stage)},{"shared_resident_weights",ggml_backend_buffer_get_size(shared)},
            {"tensor_activations",ggml_backend_buffer_get_size(activations)},{"shared_early_explicit",ggml_nbytes(sg)+ggml_nbytes(su)+ggml_nbytes(shared_act)}};
        log_mem("after_allocations");
    }
    void upload(const std::string &q,bool other){
        auto *t=weight(q);const char *s=host.host.at(key(q));
        for(auto v:ranges.at(q)){
            if(other)ck(cudaMemcpyAsync((char*)t->data+v.offset,s+v.offset,v.len,cudaMemcpyHostToDevice,dma));
            else ggml_backend_tensor_set_async(gpu,t,s+v.offset,v.offset,v.len);
        }
    }
    void shared_work(){
        shared_start.record(gpu);shared_submit_begin=ns();shared_early.run(gpu);
        shared_submit_end=ns();shared_end.record(gpu);
    }
    void first_upload(bool other){
        copy_tid=syscall(SYS_gettid);gate_copy_submit_begin=ns();upload("gate_exps",other);gate_copy_submit_end=ns();
    }
    json trial(std::string mode){
        need(mode=="serial"||mode=="overlap"||mode=="early_serial"||mode=="native_serial","mode");
        uint64_t start=ns();
        if(mode=="native_serial"){
            copy_start.record(gpu);first_upload(false);uploaded.record(gpu);
        }else{
            copier.submit([&](){
                ck(cudaStreamWaitEvent(dma,released.e,0));copy_start.enqueue(dma);
                first_upload(true);uploaded.enqueue(dma);
            });
            if(mode=="overlap")shared_work();
            copier.wait();uploaded.wait(gpu);
            if(mode=="early_serial")shared_work();
        }
        gate.run(gpu);upload("up_exps",false);up.run(gpu);
        upload("down_exps",false);down.run(gpu);
        if(mode=="serial"||mode=="native_serial")shared_work();
        finish.run(gpu);released.record(gpu);ck(cudaEventSynchronize(released.e));
        uint64_t end=ns();
        return {{"mode",mode},{"start_ns",start},{"end_ns",end},{"wall_ms",double(end-start)/1e6},
            {"host_tid",syscall(SYS_gettid)},{"copy_tid",copy_tid},{"gate_copy_submit_begin",gate_copy_submit_begin},
            {"gate_copy_submit_end",gate_copy_submit_end},{"shared_submit_begin",shared_submit_begin},{"shared_submit_end",shared_submit_end},
            {"gate_copy_bracket_ms",elapsed(copy_start,uploaded)},{"shared_bracket_ms",elapsed(shared_start,shared_end)},
            {"gate_copy_to_shared_start_ms",elapsed(copy_start,shared_start)},{"h2d_bytes",transfer_bytes}};
    }
    std::vector<char> result(Tensor *t){std::vector<char> v(ggml_nbytes(t));ggml_backend_tensor_get(t,v.data(),0,v.size());return v;}
    ~Layer(){ggml_backend_synchronize(gpu);cudaStreamDestroy(dma);ggml_backend_buffer_free(activations);ggml_backend_buffer_free(shared);ggml_backend_buffer_free(stage);
        ggml_free(context);ggml_free(shared_meta);ggml_free(weight_meta);ggml_backend_free(gpu);}
};
static json diff(const std::vector<char> &a,const std::vector<char> &b) {
    need(a.size()==b.size()&&a.size()%4==0,"diff shape");size_t count=0;double maxabs=0,sq=0;long bad=0;
    for(size_t i=0;i<a.size();i+=4){float x,y;std::memcpy(&x,&a[i],4);std::memcpy(&y,&b[i],4);
       if(!std::isfinite(x)||!std::isfinite(y))++bad;
       if(!std::memcmp(&a[i],&b[i],4))continue;++count;
       double d=double(x)-y;maxabs=std::max(maxabs,std::abs(d));sq+=d*d;}
    return {{"values",a.size()/4},{"different",count},{"nonfinite_values",bad},{"max_abs",maxabs},{"rms",std::sqrt(sq/(a.size()/4))}};
}
static void wait_trace(const fs::path &p){
    uint64_t until=ns()+60ULL*1000000000;while(!fs::exists(p)){need(ns()<until && !fs::exists(p.parent_path()/"failed.json"),"trace control timeout "+p.string());std::this_thread::sleep_for(std::chrono::milliseconds(10));}
}
int main(int argc,char **argv)try{
    need(argc==5,"local evidence output gguf-directory timed|trace");fs::path ev=argv[1],out=argv[2];std::string mode=argv[4];
    json providers=json::object();
    for(const char *name:{"ggml_backend_cuda_init","ggml_backend_graph_compute_async","ggml_mul_mat_id","cudaMemcpyAsync","cublasGemmEx"}){
        Dl_info info{};void *fn=dlsym(RTLD_DEFAULT,name);need(fn&&dladdr(fn,&info),"dynamic provider");
        providers[name]=fs::canonical(info.dli_fname);
    }
    save(out/"providers.json",providers);
    ck(cudaSetDevice(0));Layer l(ev,out,argv[3]);
    const auto reference=bytes(ev/"layer/ffn_out-7.bin"),rr=bytes(ev/"layer/ffn_moe_out-7.bin"),ss=bytes(ev/"layer/ffn_swiglu_limited-7.bin");
    std::vector<char> baseline;json quality=json::object(),warm=json::array(),rows=json::array();
    for(const std::string m:{"native_serial","serial","overlap","early_serial"}){
        auto r=l.trial(m);auto actual=l.result(l.joined);auto ro=l.result(l.routed);auto sh=l.result(l.shared_act);
        if(baseline.empty())baseline=actual;
        quality[m]={{"joined_vs_live",diff(actual,reference)},{"routed_vs_live",diff(ro,rr)},{"shared_activation_vs_live",diff(sh,ss)},{"joined_vs_local_native",diff(actual,baseline)}};
        binary(out/(m+"-joined.f32"),actual);if(m=="native_serial"){binary(out/"routed.f32",ro);binary(out/"shared-activation.f32",sh);}
        warm.push_back(r);save(out/"quality.json",quality);
    }
    for(const auto *m:{"serial","overlap","early_serial","native_serial"})l.trial(m);
    l.log_mem("after_warmup");save(out/"memory.json",l.mem);
    auto go=[&](const std::string &m,const std::string &set,int pair,int index){
        auto v=l.trial(m);v["set"]=set;v["pair"]=pair;v["index"]=index;
        auto actual=l.result(l.joined);v["same_local_output"]=actual==baseline;v["same_live_output"]=actual==reference;rows.push_back(v);
    };
    if(mode=="timed"){
        int n=0;
        for(int i=0;i<12;i++){auto order=[&](std::string left,std::string right,std::string label,bool flip,int g){
              if(flip)std::swap(left,right);go(left,label,g,0);go(right,label,g,1);};
            order("serial","overlap","primary",i%2,i);
            if(i<8)order("early_serial","overlap","order_control",!(i%2),i);
            if(i%2==0){order("serial","serial","repeat",false,n);order("native_serial","serial","native_control",n%2,n);++n;}
        }
    }else{
        need(mode=="trace","trace mode");fs::path dir=std::getenv("X9_TRACE_DIR");wait_trace(dir/"loaded.json");
        std::ofstream(dir/"start").close();wait_trace(dir/"armed.json");
        go("serial","trace",0,0);go("overlap","trace",0,1);go("early_serial","trace",1,0);go("native_serial","trace",1,1);
        std::ofstream(dir/"stop").close();wait_trace(dir/"complete.json");
    }
    save(out/"measurements.json",rows);save(out/"warmup.json",warm);return 0;
}catch(const std::exception &e){std::fprintf(stderr,"local FFN: %s\n",e.what());return 1;}
