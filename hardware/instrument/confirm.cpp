// Identical layer/graphs/events as the first local trial. Only the comparison schedule changes.
#define main first_experiment_main
#include "local.cpp"
#undef main
#include <random>
#include <sched.h>
struct Block {std::string family,a,b;bool reversed;int repetition;};
int main(int argc,char **argv)try{
    need(argc==5&&std::string(argv[4])=="confirm","confirm arguments");
    fs::path ev=argv[1],out=argv[2];ck(cudaSetDevice(0));Layer l(ev,out,argv[3]);
    json providers=json::object();for(const char *key:{"ggml_backend_cuda_init","ggml_backend_graph_compute_async","ggml_mul_mat_id","cudaMemcpyAsync","cublasGemmEx"}){
        Dl_info i{};need(dladdr(dlsym(RTLD_DEFAULT,key),&i),"provider");providers[key]=fs::canonical(i.dli_fname);}
    save(out/"providers.json",providers);
    const auto expected=bytes(ev/"layer/ffn_out-7.bin");
    for(int i=0;i<3;i++)for(auto *m:{"native_serial","overlap","early_serial","serial"}){
        l.trial(m);need(l.result(l.joined)==expected,"warmup live FFN comparison");}
    std::vector<Block> schedule;
    for(int i=0;i<16;i++)schedule.push_back({"native_vs_overlap","native_serial","overlap",bool(i%2),i});
    for(int i=0;i<8;i++){
        schedule.push_back({"matched_order","early_serial","overlap",bool(i%2),i});
        schedule.push_back({"same_mode","native_serial","native_serial",bool(i%2),i});
    }
    std::mt19937 gen(6102017);std::shuffle(schedule.begin(),schedule.end(),gen);
    json rows=json::array();int block=0;
    for(const auto &s:schedule){
        std::string first=s.reversed?s.b:s.a, second=s.reversed?s.a:s.b;std::array<std::string,4> modes={first,second,second,first};
        for(int i=0;i<4;i++){
            int cpua=sched_getcpu();auto v=l.trial(modes[i]);v["cpu_main_before"]=cpua;v["cpu_main_after"]=sched_getcpu();
            v["block"]=block;v["set"]=s.family;v["repetition"]=s.repetition;v["index"]=i;v["reversed"]=s.reversed;
            v["same_live_output"]=l.result(l.joined)==expected;need(v["same_live_output"].get<bool>(),"confirm FFN output differs");
            rows.push_back(v);
        }
        ++block;
    }
    l.log_mem("after_confirm");save(out/"memory.json",l.mem);save(out/"measurements.json",rows);return 0;
}catch(const std::exception&e){std::fprintf(stderr,"confirm: %s\n",e.what());return 1;}
