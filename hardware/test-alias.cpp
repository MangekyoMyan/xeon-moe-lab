#include "llama-graph.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "pair-graph.hpp"
#include <iostream>
int main() {
    ggml_context_ptr ctx(ggml_init({2<<20,nullptr,true}));
    ggml_backend_ptr cpu(ggml_backend_cpu_init());
    auto * a=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_F32,512,256);
    auto * b=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_F32,512,256);
    ggml_set_name(a,"raw-SWA-a");ggml_set_name(b,"raw-SWA-b");
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_buffer(cpu.get(),2*ggml_nbytes(a)));
    uint8_t * addr=static_cast<uint8_t*>(ggml_backend_buffer_get_base(buf.get()));
    pair7::require(ggml_backend_tensor_alloc(buf.get(),a,addr)==GGML_STATUS_SUCCESS,"buffer a");
    pair7::require(ggml_backend_tensor_alloc(buf.get(),b,addr+ggml_nbytes(a))==GGML_STATUS_SUCCESS,"buffer b");
    auto * src=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_F32,512,1);
    auto * idx=ggml_new_tensor_1d(ctx.get(),GGML_TYPE_I64,1);
    auto * write=ggml_set_rows(ctx.get(),a,src,idx);
    auto reader=[&](ggml_tensor * t) {auto * v=ggml_view_2d(ctx.get(),t,512,8,t->nb[1],3*t->nb[1]);return ggml_sqr(ctx.get(),v);};
    auto interval=[&](ggml_tensor * n) {auto * g=ggml_new_graph_custom(ctx.get(),32,false);ggml_build_forward_expand(g,n);return pair7::access(g,0,ggml_graph_n_nodes(g));};
    auto w=interval(write), same=interval(reader(a)), other=interval(reader(b));
    pair7::require(w.writes.size()==1 && !same.reads.empty() && !other.reads.empty(),"actual strided tensors");
    bool rejected=false;
    try {pair7::no_overlap(w.writes,same.reads);} catch(const std::runtime_error &) {rejected=true;}
    pair7::require(rejected,"same physical row must be rejected");
    pair7::no_overlap(w.writes,other.reads);
    auto * only_view=ggml_view_2d(ctx.get(),a,512,8,a->nb[1],3*a->nb[1]);
    auto metadata=interval(only_view);
    pair7::require(metadata.writes.empty() && metadata.reads.empty(),"view creation must have no physical access");
    std::cout<<"same underlying SWA storage rejected; separate physical storage accepted; 512 x 256 F32\n";
}
