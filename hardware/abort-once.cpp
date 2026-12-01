// Fault injection is private to an explicitly armed, synthetic quality session.
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
extern "C" ggml_status ggml_backend_graph_compute_async(ggml_backend_t b,ggml_cgraph * graph) {
    static auto real=reinterpret_cast<decltype(&ggml_backend_graph_compute_async)>(dlsym(RTLD_NEXT,"ggml_backend_graph_compute_async"));
    const char * name=std::getenv("X9_PAIR_ABORT_LAB");
    if(!real)std::abort();
    if(name) {
        std::filesystem::path dir(name);
        if(std::filesystem::exists(dir/"arm-abort")) {
            for(int i=0;i<ggml_graph_n_nodes(graph);i++) {
                const auto *t=ggml_graph_node(graph,i);
                if(t->op!=GGML_OP_MUL_MAT_ID || std::strcmp(t->name,"ffn_moe_gate-7.pair0"))continue;
                std::filesystem::rename(dir/"arm-abort",dir/"abort-fired");
                return GGML_STATUS_ABORTED;
            }
        }
    }
    return real(b,graph);
}
