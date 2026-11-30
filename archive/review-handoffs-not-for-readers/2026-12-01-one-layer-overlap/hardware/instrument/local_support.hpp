#pragma once
#include "ggml.h"
#include "gguf.h"
#include "ggml-cuda.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "json.hpp"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
using json=nlohmann::json;
namespace fs=std::filesystem;
static void need(bool x,const std::string &m){if(!x)throw std::runtime_error(m);}
static void ck(cudaError_t x){if(x!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(x));}
static uint64_t ns(){timespec t{};clock_gettime(CLOCK_MONOTONIC,&t);return uint64_t(t.tv_sec)*1000000000+t.tv_nsec;}
static json load(const fs::path &p){std::ifstream f(p);need(bool(f),"open "+p.string());return json::parse(f);}
static void save(const fs::path &p,const json &v){auto tmp=p.string()+".tmp";std::ofstream f(tmp);f<<v.dump(2)<<'\n';f.close();need(bool(f),p.string());fs::rename(tmp,p);}
static std::vector<char> bytes(const fs::path &p){std::ifstream f(p,std::ios::binary|std::ios::ate);need(bool(f),p.string());size_t n=f.tellg();std::vector<char> v(n);f.seekg(0);f.read(v.data(),n);need(bool(f),p.string());return v;}
static void binary(const fs::path &p,const std::vector<char> &v){std::ofstream f(p,std::ios::binary);f.write(v.data(),v.size());f.close();need(bool(f),"write "+p.string());}
struct Event {
    cudaEvent_t e=nullptr;ggml_backend_event wrap{};
    Event(ggml_backend_t b){ck(cudaEventCreate(&e));wrap.device=ggml_backend_get_device(b);wrap.context=e;}
    Event(const Event &)=delete;Event &operator=(const Event &)=delete;
    ~Event(){cudaEventDestroy(e);}
    void record(ggml_backend_t b){ggml_backend_event_record(&wrap,b);}
    void enqueue(cudaStream_t s){ck(cudaEventRecord(e,s));}
    void wait(ggml_backend_t b){ggml_backend_event_wait(b,&wrap);}
};
static double elapsed(Event &a,Event &b){float v=0;ck(cudaEventElapsedTime(&v,a.e,b.e));return v;}
struct MapFile {
    void *base=nullptr;size_t length=0;
    explicit MapFile(const fs::path &path){
        int fd=open(path.c_str(),O_RDONLY);need(fd>=0,"open GGUF");struct stat s{};need(fstat(fd,&s)==0,"fstat");
        length=s.st_size;base=mmap(nullptr,length,PROT_READ,MAP_PRIVATE,fd,0);close(fd);need(base!=MAP_FAILED,"mmap GGUF");
    }
    ~MapFile(){if(base && base!=MAP_FAILED)munmap(base,length);}
};
struct Weights {
    std::map<std::string,std::unique_ptr<MapFile>> files;
    std::map<std::string,const char*> host;
    std::vector<std::pair<uintptr_t,uintptr_t>> registered;
    Weights(const json &spec,const fs::path &model_dir){
        const auto page=uintptr_t(sysconf(_SC_PAGESIZE));std::vector<std::pair<uintptr_t,uintptr_t>> ranges;
        for(auto &[name,item]:spec.items()){
            const std::string path=item.at("file");if(!files.count(path))files[path]=std::make_unique<MapFile>(model_dir/path);
            auto &map=*files[path];size_t off=item.at("offset"),len=item.at("bytes");need(off+len<=map.length,"tensor outside shard");
            const char *ptr=(const char*)map.base+off;host[name]=ptr;
            if(name.find("_exps.weight")!=std::string::npos){
                auto a=(uintptr_t)ptr&~(page-1),z=((uintptr_t)ptr+len+page-1)&~(page-1);ranges.push_back({a,z});
            }
        }
        std::sort(ranges.begin(),ranges.end());std::vector<std::pair<uintptr_t,uintptr_t>> merge;
        for(auto r:ranges){if(!merge.empty()&&r.first<=merge.back().second)merge.back().second=std::max(merge.back().second,r.second);else merge.push_back(r);}
        for(auto [a,z]:merge){ck(cudaHostRegister((void*)a,z-a,cudaHostRegisterReadOnly|cudaHostRegisterPortable));registered.push_back({a,z});}
    }
    ~Weights(){for(auto [a,z]:registered){(void)z;cudaHostUnregister((void*)a);}}
};
struct Range{size_t offset,len;};
struct CopyThread {
    std::mutex lock;std::condition_variable changed;bool pending=false,submitted=false,quit=false;
    std::exception_ptr error;std::function<void()> work;std::thread thread;
    CopyThread():thread([this](){
        std::unique_lock<std::mutex> guard(lock);
        for(;;){changed.wait(guard,[&]{return pending||quit;});if(quit)return;auto task=work;pending=false;
            guard.unlock();try{ck(cudaSetDevice(0));task();}catch(...){std::lock_guard<std::mutex> f(lock);error=std::current_exception();}
            guard.lock();submitted=true;changed.notify_all();}
    }){}
    void submit(std::function<void()> f){std::lock_guard<std::mutex> guard(lock);work=std::move(f);submitted=false;pending=true;changed.notify_all();}
    void wait(){std::unique_lock<std::mutex> g(lock);changed.wait(g,[&]{return submitted;});if(error)std::rethrow_exception(error);}
    ~CopyThread(){{std::lock_guard<std::mutex> g(lock);quit=true;changed.notify_all();}thread.join();}
};
