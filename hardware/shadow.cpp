// Private quality-only shim. Requests additional real output rows inside the same logical batch.
#include "llama.h"
#include "llama-batch.h"
#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <sstream>
namespace fs=std::filesystem;
static bool shadow_capacity=false;
extern "C" llama_context * llama_init_from_model(llama_model * model,llama_context_params params) {
    static auto real=reinterpret_cast<decltype(&llama_init_from_model)>(dlsym(RTLD_NEXT,"llama_init_from_model"));
    if(!real)std::abort();
    if(const char * dir=std::getenv("X9_PAIR_LAB")) {
        std::ofstream f(fs::path(dir)/"quality-cap.log",std::ios::app);
        f<<params.n_outputs_max<<" "<<params.n_outputs_max_per_seq<<" ";
        params.n_outputs_max=4;
        params.n_outputs_max_per_seq=4;
        f<<params.n_outputs_max<<" "<<params.n_outputs_max_per_seq<<"\n";
        shadow_capacity=true;
    }
    return real(model,params);
}
extern "C" int32_t llama_process(llama_context * ctx,llama_process_type type,llama_batch_ext * batch) {
    static auto real=reinterpret_cast<decltype(&llama_process)>(dlsym(RTLD_NEXT,"llama_process"));
    const char * root=std::getenv("X9_PAIR_LAB"); if(!real)std::abort();
    if(!root || !batch || type!=LLAMA_PROCESS_TYPE_DECODE)return real(ctx,type,batch);
    const fs::path dir(root);
    std::string mode;int first=-1,diag=0;
    if(!(std::ifstream(dir/"control")>>mode>>first>>diag)||!diag)return real(ctx,type,batch);
    if(!shadow_capacity)return -3;
    std::vector<int> added, rows;
    for(size_t i=0;i<batch->tokens.size();i++) {
        auto & t=batch->tokens[i];
        int p=t.pos[0];
        bool shadow=p==first+127 || p==first+128 || p==first+255;
        if (shadow && !t.output) {added.push_back(i);t.output=true;}
        if(t.output)rows.push_back(i);
    }
    int rc=real(ctx,type,batch);
    for(int i:added)batch->tokens[i].output=false;
    std::ofstream calls(dir/"shadow.log",std::ios::app);
    calls<<rc<<" "<<batch->tokens.front().pos[0]<<" "<<batch->tokens.size();
    if(rc==0)for(int i:rows) {
        const auto * f=llama_get_logits_ith(ctx,i);
        if(!f || llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)))!=129280)std::abort();
        int pos=batch->tokens[i].pos[0];
        std::ofstream out(dir/("row-"+std::to_string(pos)+".f32"),std::ios::binary);
        out.write(reinterpret_cast<const char*>(f),129280*4);out.close();if(!out)std::abort();
        calls<<" "<<pos;
    }
    calls<<"\n";
    return rc;
}
