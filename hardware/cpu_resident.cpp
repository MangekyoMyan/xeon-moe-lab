// Separate footprint observations outside the constructor/phase timings.
#include "llama-graph.h"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <vector>
#include <sched.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <unistd.h>
static void need(bool ok){if(!ok)std::abort();}
using Results=std::array<std::unique_ptr<llm_graph_result>,3>;
static void report(const char *phase,const Results &v){
    size_t bytes=0,cap=0,resident=0,total=0;
    long ps=sysconf(_SC_PAGESIZE);need(ps>0);
    for(const auto &p:v)if(p){
        auto ptr=reinterpret_cast<uintptr_t>(p->buf_compute_meta.data());
        auto first=ptr-(ptr%ps);auto n=(ptr-first+p->buf_compute_meta.size()+ps-1)/ps;
        std::vector<unsigned char> bits(n);
        need(mincore(reinterpret_cast<void*>(first),n*ps,bits.data())==0);
        for(auto b:bits)resident+=bool(b&1);
        total+=n;bytes+=p->buf_compute_meta.size();cap+=p->buf_compute_meta.capacity();
    }
    std::ifstream f("/proc/self/smaps_rollup");std::string line;unsigned long rss=0,anon=0;
    while(std::getline(f,line)){
        if(line.rfind("Rss:",0)==0)rss=std::strtoul(line.c_str()+4,nullptr,10);
        if(line.rfind("Anonymous:",0)==0)anon=std::strtoul(line.c_str()+10,nullptr,10);
    }
    int policy=-1;unsigned long mask=0;need(syscall(SYS_get_mempolicy,&policy,&mask,sizeof(mask)*8,nullptr,0)==0);
    need(rss&&anon);
    std::printf("%s %zu %zu %zu %zu %lu %lu %d %lu %d %d\n",phase,bytes,cap,resident,total,rss*1024,anon*1024,policy,mask,sched_getcpu(),prctl(PR_GET_THP_DISABLE,0,0,0,0));
}
int main(int argc,char **argv){
    need(argc==2&&prctl(PR_SET_THP_DISABLE,1,0,0,0)==0);
    long limit=std::strtol(argv[1],nullptr,10);need(limit>0&&limit<100000);
    Results objects;report("before",objects);
    for(int i=0;i<3;i++)objects[i]=std::make_unique<llm_graph_result>(i==2?limit*2:limit);
    report("after_construct",objects);
    for(auto &p:objects)p->reset();
    report("after_reset",objects);
    for(auto it=objects.rbegin();it!=objects.rend();++it)it->reset();
    report("after_destroy",objects);
}
