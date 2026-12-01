#pragma once
#include "local_support.hpp"
#include "ggml-impl.h"
#include <memory>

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

struct Group {
    ggml_backend_t gpu; ggml_context *context; ggml_backend_buffer_t activations;
    Tensor *x,*x3,*ids,*slots,*scale,*routed,*shared_act,*joined;
    Graph gate,up,down,shared_early,finish;
    const fs::path fixtures;
    const json dag;
    const std::vector<int32_t> route;
    std::vector<char> reference,reference_routed,reference_shared;
    Tensor *name(Tensor *t,const char *n){
        ggml_set_name(t,n);
        for(const auto &v:dag)if(v.at("name")==n) {
            auto params=v.at("op_params").get<std::vector<int32_t>>();
            need(params.size()*sizeof(int32_t)==sizeof(t->op_params),"op params");
            std::memcpy(t->op_params,params.data(),sizeof(t->op_params));break;
        }
        return t;
    }

    Group(ggml_backend_t backend, const std::map<std::string,Tensor*> &weights, const fs::path &dir,
          const std::vector<int32_t> &ordered_ids):
        gpu(backend), fixtures(dir),dag(load(dir/"dag.json")),route(ordered_ids) {
        need(route.size()==128*6,"ordered top-6 IDs");for(int32_t id:route)need(id>=0&&id<384,"invalid route");
        context=ggml_init({8*1024*1024,nullptr,true});need(context,"group metadata");        x=ggml_new_tensor_2d(context,GGML_TYPE_F32,5120,128);ggml_set_name(x,"ffn_norm-7");
        x3=ggml_reshape_3d(context,x,5120,1,128);
        slots=ggml_new_tensor_2d(context,GGML_TYPE_I32,384,128);
        ids=ggml_view_2d(context,slots,6,128,384*4,0);ggml_set_name(ids,"ffn_moe_topk-7");
        scale=ggml_new_tensor_3d(context,GGML_TYPE_F32,1,6,128);ggml_set_name(scale,"ffn_moe_weights_scaled-7");
        auto *rg=name(ggml_mul_mat_id(context,weights.at("gate_exps"),x3,ids),"ffn_moe_gate-7");
        auto *ru=name(ggml_mul_mat_id(context,weights.at("up_exps"),x3,ids),"ffn_moe_up-7");
        auto *ra=name(ggml_swiglu_clamp(context,rg,ru,10.0f),"ffn_moe_swiglu_limited-7");
        auto *rd=name(ggml_mul_mat_id(context,weights.at("down_exps"),ra,ids),"ffn_moe_down-7");
        auto *rw=name(ggml_mul(context,rd,scale),"ffn_moe_weighted-7");
        std::vector<Tensor*> down_ops={rd,rw},views;
        for(int i=0;i<6;i++){auto *v=ggml_view_2d(context,rw,5120,128,rw->nb[2],i*rw->nb[1]);views.push_back(v);down_ops.push_back(v);}
        routed=views[0];for(int i=1;i<6;i++){routed=ggml_add(context,routed,views[i]);down_ops.push_back(routed);}
        name(routed,"ffn_moe_out-7");
        auto *sg=name(ggml_mul_mat(context,weights.at("gate_shexp"),x),"ffn_gate-7");
        auto *su=name(ggml_mul_mat(context,weights.at("up_shexp"),x),"ffn_up-7");
        shared_act=name(ggml_swiglu_clamp(context,sg,su,10.0f),"ffn_swiglu_limited-7");
        auto *sd=name(ggml_mul_mat(context,weights.at("down_shexp"),shared_act),"ffn_shexp-7");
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
        const auto &ordered=route;
        std::vector<int32_t> backing(384*128,0);for(int t=0;t<128;t++)std::copy_n(ordered.data()+t*6,6,backing.data()+t*384);
        ggml_backend_tensor_set(slots,backing.data(),0,backing.size()*4);

        ggml_backend_synchronize(gpu);
        reference=bytes(fixtures/"ffn_out-7.bin");
        reference_routed=bytes(fixtures/"ffn_moe_out-7.bin");
        reference_shared=bytes(fixtures/"ffn_swiglu_limited-7.bin");
    }
    ~Group(){ggml_backend_buffer_free(activations);ggml_free(context);}
    void projection(int i) {
        if(i==0)gate.run(gpu);
        else if(i==1)up.run(gpu);
        else {down.run(gpu);shared_early.run(gpu);finish.run(gpu);}
    }
    std::vector<char> result(Tensor *t) const {
        std::vector<char> v(ggml_nbytes(t));ggml_backend_tensor_get(t,v.data(),0,v.size());return v;
    }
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
